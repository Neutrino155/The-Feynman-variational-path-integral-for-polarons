import numpy as np, warnings
warnings.filterwarnings("ignore")
from scipy.optimize import minimize
from scipy.linalg import solve, eig
# 1D tight-binding Holstein, hbar=omega0=1, gamma=1 -> J=1, g^2 = 2 alpha_H / gamma
J=1.0; w0=1.0
qs,qw=np.polynomial.legendre.leggauss(256); qs=np.pi*qs; qw=qw/qw.sum()
def c(l): return l*np.log(l/J)-l+J
def binding(Mfun,pi):
    tot=0.0
    for q,wq in zip(qs,qw):
        M=Mfun(q); n=M.shape[0]
        x=solve(w0*np.eye(n)-M,np.ones(n))
        tot+=wq*np.real(pi@x)
    return tot
def stat(M0):
    w,v=eig(M0.T); i=np.argmin(abs(w)); p=np.real(v[:,i]); return p/p.sum()
def trial1(Jp,g2):
    return -2*J+2*c(Jp)-g2*np.sum(qw/(w0+Jp*2*(1-np.cos(qs))))
def memwalk(p,g2):
    l0,lb,lf,ka=np.exp(np.clip(p,-12,6))
    # 1D states: 0, +, -
    def M(q):
        e=np.exp(1j*q); em=np.exp(-1j*q)
        A=np.zeros((3,3),complex)
        A[0,1]=l0*e; A[0,2]=l0*em; A[0,0]=-2*l0
        A[1,0]=lb*em+ka; A[1,1]=lf*e-(lb+lf+ka)
        A[2,0]=lb*e+ka; A[2,2]=lf*em-(lb+lf+ka)
        return A
    pi=stat(np.real(M(0.0)))
    cost=2*pi[0]*c(l0)+(1-pi[0])*(c(lb)+c(lf))
    return -2*J+cost-g2*binding(M,pi)
def tether(p,g2,D=6):
    lam,k,ka=np.exp(np.clip(p[:3],-12,6))
    d=np.arange(-D,D+1); n=len(d); V=0.5*k*d**2
    def rate(base,i,j): return base*np.exp(-(V[j]-V[i])/2)
    def M(q):
        A=np.zeros((n,n),complex)
        for i in range(n):
            if i+1<n:
                A[i,i+1]+=rate(lam,i,i+1)*np.exp(1j*q)   # electron right: d+1
                A[i,i+1]+=rate(ka,i,i+1)                  # anchor left: d+1
            if i-1>=0:
                A[i,i-1]+=rate(lam,i,i-1)*np.exp(-1j*q)
                A[i,i-1]+=rate(ka,i,i-1)
            A[i,i]=-(np.sum(np.abs([rate(lam,i,j) for j in (i-1,i+1) if 0<=j<n]))+np.sum([rate(ka,i,j) for j in (i-1,i+1) if 0<=j<n]))
        return A
    pi=stat(np.real(M(0.0)))
    cost=0.0
    for i in range(n):
        for j in (i-1,i+1):
            # electron jump rate lam_e(d); outside truncation the rate is 0 -> c(0)=J
            cost+=pi[i]*(c(rate(lam,i,j)) if 0<=j<n else J)
    return -2*J+cost-g2*binding(M,pi)
def opt(f,x0s,g2):
    best=None
    for x0 in x0s:
        r=minimize(lambda p: f(p,g2),x0,method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-8,maxiter=4000,maxfev=4000))
        if best is None or r.fun<best.fun: best=r
    return best
if __name__=="__main__":
    import sys
    out=[]
    for aH in [0.25,0.5,1.0,1.5,1.75,2.0,2.5,3.0,4.0]:
        g2=2*aH
        r1=minimize(lambda p: trial1(np.exp(p[0]),g2),[0.0],method='Nelder-Mead')
        r1b=minimize(lambda p: trial1(np.exp(p[0]),g2),[-g2],method='Nelder-Mead')
        E1=min(r1.fun,r1b.fun)
        rm=opt(memwalk,[[0,0,0,0],[-2,2,-2,-6],[-1,1,-1,0]],g2)
        rt=opt(tether,[[0,0,-1],[0,1,-3],[0.5,2,-6],[-1,0.5,0]],g2)
        print(f"aH={aH} TrialI={E1:.4f} memory={rm.fun:.4f} tether={rt.fun:.4f} tether_params={np.round(np.exp(rt.x),4)}",flush=True)
        out.append([aH,E1,rm.fun,rt.fun,*np.exp(rt.x)])
    np.savetxt('walks.txt',out)
