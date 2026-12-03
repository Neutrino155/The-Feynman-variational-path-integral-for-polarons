// Minimal diagrammatic Monte Carlo for the 3D Frohlich polaron ground-state energy (p = 0), used only to time
// DiagMC against the variational/SMC route on the same machine.  Prokof'ev-Svistunov expansion of G(p=0, tau);
// updates: add/remove a phonon arc, resample the diagram length; energy from the scaling (virial) estimator
//   E = mu + < A - 2n > / tau,   A = int (p^2/2 - mu) dt + sum_arcs (t2 - t1),
// collected for tau in [tmin, tmax] where G is dominated by the ground state.  One independent chain per thread.
// usage: ./diagmc alpha mu tmin tmax seconds threads
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>
#include <omp.h>
struct Arc { double t1, t2, q[3]; };
int main(int argc, char** argv) {
  double alpha = atof(argv[1]), mu = atof(argv[2]), tmin = atof(argv[3]), tmax = atof(argv[4]), secs = atof(argv[5]);
  int nth = atoi(argv[6]);
  const double C = std::sqrt(2.0) * alpha / (4 * M_PI * M_PI);      // per-arc factor in d^3q measure, / q^2
  std::vector<double> esum(nth), e2sum(nth); std::vector<long> ecnt(nth); std::vector<double> bm(nth * 1000); std::vector<int> nbm(nth);
  std::vector<long> steps(nth);
  #pragma omp parallel num_threads(nth)
  {
    int id = omp_get_thread_num();
    std::mt19937_64 rng(12345 + 7919 * id);
    std::uniform_real_distribution<double> U(0, 1); std::normal_distribution<double> N(0, 1);
    std::vector<Arc> arcs; double tau = 0.5 * (tmin + tmax);
    // momentum-weighted kinetic integral over [a,b] with an extra momentum -q on that interval
    auto kin_change = [&](double a, double b, const double* q) {
      // integral over [a,b] of ((p - q)^2 - p^2)/2 = -p.q + q^2/2, p(t) = -sum of arcs covering t
      std::vector<std::pair<double,int>> ev; ev.reserve(2 * arcs.size() + 2);
      double res = 0, q2 = q[0]*q[0]+q[1]*q[1]+q[2]*q[2];
      // integral of p(t).q over [a,b] = - sum_arcs q_arc.q * overlap(arc, [a,b])
      double pq = 0;
      for (auto& A : arcs) { double lo = std::max(a, A.t1), hi = std::min(b, A.t2); if (hi > lo) pq -= (A.q[0]*q[0]+A.q[1]*q[1]+A.q[2]*q[2]) * (hi - lo); }
      res = -pq + 0.5 * q2 * (b - a);
      return res;
    };
    auto action = [&]() {   // A = int (p^2/2 - mu) dt + sum arc lengths
      std::vector<double> ts{0.0, tau}; for (auto& A : arcs) { ts.push_back(A.t1); ts.push_back(A.t2); }
      std::sort(ts.begin(), ts.end());
      double kin = 0;
      for (size_t i = 0; i + 1 < ts.size(); ++i) {
        double mid = 0.5 * (ts[i] + ts[i+1]), p[3] = {0,0,0};
        for (auto& A : arcs) if (A.t1 < mid && mid < A.t2) for (int k=0;k<3;++k) p[k] -= A.q[k];
        kin += (0.5*(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]) - mu) * (ts[i+1] - ts[i]);
      }
      double ph = 0; for (auto& A : arcs) ph += A.t2 - A.t1;
      return kin + ph;
    };
    auto t0 = std::chrono::steady_clock::now();
    long it = 0; double eacc = 0; long ecount = 0; double blk = 0; long blkn = 0;
    while (true) {
      ++it;
      double r = U(rng);
      if (r < 0.4) {                       // add an arc
        double t1 = U(rng) * tau, dtp = -std::log(1 - U(rng)), t2 = t1 + dtp;
        if (t2 < tau) {
          double q[3]; for (int k=0;k<3;++k) q[k] = N(rng) / std::sqrt(dtp);
          double q2 = q[0]*q[0]+q[1]*q[1]+q[2]*q[2];
          double g = std::pow(dtp / (2*M_PI), 1.5) * std::exp(-0.5*q2*dtp);
          double R = C / q2 * std::exp(-kin_change(t1, t2, q)) * tau / g * (0.4 / 0.4) / (arcs.size() + 1);
          if (U(rng) < R) arcs.push_back({t1, t2, {q[0], q[1], q[2]}});
        }
      } else if (r < 0.8) {                // remove an arc
        if (!arcs.empty()) {
          size_t j = rng() % arcs.size(); Arc A = arcs[j];
          arcs[j] = arcs.back(); arcs.pop_back();
          double dtp = A.t2 - A.t1, q2 = A.q[0]*A.q[0]+A.q[1]*A.q[1]+A.q[2]*A.q[2];
          double g = std::pow(dtp / (2*M_PI), 1.5) * std::exp(-0.5*q2*dtp);
          double Radd = C / q2 * std::exp(-kin_change(A.t1, A.t2, A.q)) * tau / g / (arcs.size() + 1);
          if (!(U(rng) < 1.0 / Radd)) arcs.push_back(A);
        }
      } else {                             // resample the diagram length: last segment has p = 0, weight e^{mu dt}
        double tl = 0; for (auto& A : arcs) tl = std::max(tl, A.t2);
        double nt = tl - std::log(1 - U(rng)) / (-mu);
        if (nt < tmax) tau = nt;
      }
      if (it % 50 == 0 && tau > tmin) {
        double E = mu + (action() - 2.0 * arcs.size()) / tau;
        eacc += E; ecount++; blk += E; blkn++;
        if (blkn == 2000) { if (nbm[id] < 1000) bm[id*1000 + nbm[id]++] = blk / blkn; blk = 0; blkn = 0; }
      }
      if (it % 100000 == 0) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > secs) break;
      }
    }
    esum[id] = eacc; ecnt[id] = ecount; steps[id] = it;
  }
  // independent chains: error from the spread of the per-thread means (robust to autocorrelation)
  std::vector<double> tm; for (int i=0;i<nth;++i) if (ecnt[i]) tm.push_back(esum[i] / ecnt[i]);
  double m = 0; for (double x : tm) m += x; m /= tm.size();
  double v = 0; for (double x : tm) v += (x-m)*(x-m); v /= (tm.size()-1);
  long tot = 0; for (auto s : steps) tot += s;
  printf("alpha=%g E=%.5f +- %.5f  chains=%zu  steps=%ld  core-seconds=%.0f\n", alpha, m, std::sqrt(v / tm.size()), tm.size(), tot, secs * nth);
}
