#!/usr/bin/env python3
"""Single entry point for every figure and benchmark of the review.

    python workflow.py list                     # all targets, the figures they write, cost
    python workflow.py run bench_lattice        # one target (compute -> diagnostics -> plot)
    python workflow.py run benchmarks           # a group: benchmarks | revision | legacy | all
    python workflow.py run lat_ed --compute     # legacy target: also rerun its compute scripts first
    python workflow.py check                    # print the stored diagnostics of all benchmarks
Options: --jobs N (default: all cores, or $PVPI_JOBS), --force (ignore cached results).

Three kinds of targets
  benchmarks  native sweeps in benchmarks/ built on the pvpi library: cached data in data/<name>.json
              (keyed on their parameters), diagnostics in data/diagnostics/<name>.json, figure in ../figs/
  revision    the figure scripts of new_figures/ and open_problems/ (December 2026 revision)
  legacy      the original figure scripts; run in their own folder exactly as before
"""
import os, sys, json, time, argparse, subprocess, importlib

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

# name: (group, figures, folder, plot command, compute commands, cost)
T = {}


def target(name, group, figs, folder=None, plot=None, compute=(), cost="s"):
    T[name] = dict(group=group, figs=figs, folder=folder, plot=plot, compute=list(compute), cost=cost)


# --- benchmarks (native) ------------------------------------------------------------------------
target("bench_continuum", "benchmarks", ["my_T0.pdf", "my_mobility.pdf"], cost="~15 min on 48 cores")
target("bench_lattice", "benchmarks", ["lat_ed.pdf", "lat_energy.pdf"], cost="~40 min on 48 cores")
target("bench_dimer", "benchmarks", ["fig_manypolaron_bound.pdf"], cost="~15 min on 48 cores")

# --- revision figures ---------------------------------------------------------------------------
target("anisotropy", "revision", ["anisotropy.pdf"], "new_figures", "fig_anisotropy.py", cost="1 min")
target("walk_spectra", "revision", ["walk_spectra.pdf"], "new_figures", "fig_walk_spectra.py", cost="3 min")
target("materials_mobility", "revision", ["materials_mobility.pdf"], "new_figures", "fig_materials_mobility.py", cost="1 min")
target("sto_breakdown", "revision", ["sto_breakdown.pdf"], "new_figures", "fig_sto_breakdown.py",
       compute=["../open_problems/part2/run_sto.py 300"], cost="s (compute: 30 min)")
target("energy_balance", "revision", ["fig_energy_balance.pdf"], "open_problems", "figs.py",
       compute=["eb.py", "eb_reopt.py"], cost="s (compute: 1 h)")
target("beyond_gaussian", "revision", ["beyond_gaussian.pdf"], "beyond_gaussian", "fig_beyond_gaussian.py",
       compute=["optimise.py 0 3 rational", "final_eval.py 0 3"], cost="s (compute: GPU hours; see beyond_gaussian/README.md)")
target("nongauss_amortised", "revision", ["nongauss_amortised.pdf", "nongauss_response.pdf"], "beyond_gaussian", "fig_amortised.py",
       compute=["amortised/chain.sh 0 1 4 7", "ftgrid.py 1 1,2,3,4,5,6,7,8", "run_response.sh", "retier.py results/response_*.json",
                "amortised/cost.py"], cost="s (compute: ~4 GPU hours; see beyond_gaussian/README.md)")
target("nongauss_varresp", "revision", ["nongauss_varresp.pdf"], "beyond_gaussian", "fig_varresp.py",
       compute=["varopt.py", "run_charfn.sh 0 1,1 3,5 5,5", "varresp.py", "fwdfit.py", "selfcons.py"],
       cost="s (compute: ~1 CPU-node hour + 1 GPU hour)")
target("nongauss_families", "revision", ["nongauss_families.pdf"], "beyond_gaussian", "fig_families.py",
       compute=["chainopt.py N1 A B", "chainresp.py N1 A B"], cost="s (compute: ~1.5 CPU-node hours)")
target("optgauss_diagmc", "revision", ["optgauss_diagmc.pdf"], "open_problems/part2", "compare2.py",
       compute=["rot.py", "rot2.py"], cost="s (compute: hours)")

# --- legacy figure scripts ----------------------------------------------------------------------
CL = "continuum_and_lattice"
target("continuum_thermal", "legacy", ["my_thermal.pdf"], CL, "f2.py")
target("continuum_spectra", "legacy", ["my_spectra.pdf"], CL, "f4.py")
target("kernel", "legacy", ["my_kernel.pdf"], CL, "f8.py")
target("parabolic_holstein", "legacy", ["my_holstein.pdf"], CL, "f6new.py", ["f1.py", "f6a.py"])
target("thornber", "legacy", ["thornber.pdf", "thornber_feynman.pdf", "gauss_hierarchy.pdf"], CL, "fig_adv.py",
       ["thornber.py", "tf_run.py", "optg2.py", "multiN.py", "multiN3.py"])
target("misc_continuum", "legacy", ["bipolaron.pdf", "moment_bound.pdf", "niba.pdf", "trial_paths.pdf"], CL,
       "fig_new2.py", ["bipscan.py"])
target("maps", "legacy", ["cond_map.pdf", "mob_planck.pdf", "specN.pdf", "thermal_maps.pdf"], CL, "fig_repl.py",
       ["condmap2.py", "mobplanck.py", "specN.py", "thermgrid2.py"])
target("lattice_misc", "legacy", ["lat_params.pdf", "lat_mc.pdf", "landscape.pdf", "thermmass.pdf",
                                  "dsg_check.pdf", "multiN2.pdf"], CL,
       "newfigs.py params mc land mass dsg multiN", ["memscan.py", "mc_mem.py", "land.py", "fmass.py"])
target("lattice_mobility", "legacy", ["lat_mobility.pdf"], CL, "flat2.py")
target("manypolaron", "legacy", ["manypolaron.pdf"], CL, "manyfig.py")
target("dispersions", "legacy", ["dispersions.pdf"], "dispersion", "dispfig.py", ["../continuum_and_lattice/edK.py", "frohK.py"])
target("closure", "legacy", ["closure_spectra.pdf", "closure_mobility_map.pdf"], "thornber_lattice", "gridfigs.py", ["grid.py"])
target("ring_dynamics", "legacy", ["ring_dynamics.pdf"], "thornber_lattice", "ringdyn.py", ["ringcmp.py"])
target("coplots", "legacy", ["coplot_W.pdf", "coplot_limits.pdf"], "thornber_lattice", "coplots.py",
       ["../pimc/prod.py", "bench4.py", "vs_dmft.py"])
target("heom", "legacy", ["heom_dimer.pdf"], "heom", "hfig.py")
target("peierls", "legacy", ["figs_gsP.pdf", "figs_specP.pdf", "figs_mobP.pdf"], "peierls", "figsP.py", ["gridP.py"])
target("peierls_freq", "legacy", ["figs_wP.pdf"], "peierls", "figW.py", ["runW.py"])
target("peierls_multibond", "legacy", ["figs_mb.pdf"], "peierls", "figMB.py", ["runMB.py", "runMB3.py", "runMB4.py"])
target("retarded", "legacy", ["figs_ret.pdf"], "peierls", "figRet.py", ["retgrid.py"])
target("rubrene", "legacy", ["figs_rubqp.pdf"], "peierls", "figRubQP.py", ["rubqp.py"])


def run_native(name, force, jobs):
    if jobs:
        os.environ["PVPI_JOBS"] = str(jobs)
    from pvpi import util
    mod = importlib.import_module("benchmarks." + name.replace("bench_", ""))
    t0 = time.time()
    d = util.cached(name, mod.PARAMS, mod.compute, force=force)
    print(f"[{name}] data ready ({d['_meta']['seconds']} s when computed, {time.time() - t0:.1f} s now)")
    diag = mod.diagnostics(d)
    util.write_diagnostics(name, diag)
    mod.plot(d, diag)
    print(f"[{name}] diagnostics -> data/diagnostics/{name}.json; figure -> figs/{T[name]['figs'][0]}")


def sh(folder, cmd):
    print(f"  $ (cd {folder} && python {cmd})", flush=True)
    r = subprocess.run([sys.executable] + cmd.split(), cwd=os.path.join(CODE, folder))
    if r.returncode:
        raise SystemExit(f"command failed: {cmd} in {folder}")


def run(name, force=False, jobs=None, with_compute=False):
    t = T[name]
    print(f"== {name}: {', '.join(t['figs'])}")
    if t["folder"] is None:
        return run_native(name, force, jobs)
    if with_compute:
        for c in t["compute"]:
            sh(t["folder"], c)
    sh(t["folder"], t["plot"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "check"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--compute", action="store_true", help="legacy/revision: rerun compute scripts first")
    a = ap.parse_args()
    if a.cmd == "list":
        for g in ("benchmarks", "revision", "legacy"):
            print(f"\n[{g}]")
            for n, t in T.items():
                if t["group"] == g:
                    print(f"  {n:20s} {', '.join(t['figs']):60s} {t['cost']}")
        return
    if a.cmd == "check":
        for n, t in T.items():
            p = os.path.join(CODE, "data", "diagnostics", n + ".json")
            if os.path.exists(p):
                print(f"\n== {n}\n" + json.dumps(json.load(open(p)), indent=1))
        return
    names = []
    for n in a.names or ["benchmarks"]:
        if n in ("benchmarks", "revision", "legacy"):
            names += [k for k, t in T.items() if t["group"] == n]
        elif n == "all":
            names += list(T)
        else:
            names.append(n)
    for n in names:
        run(n, a.force, a.jobs, a.compute)


if __name__ == "__main__":
    main()
