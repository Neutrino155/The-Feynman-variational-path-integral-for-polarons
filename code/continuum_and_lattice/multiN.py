import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
def E_N(w,v,alpha):
    w=np.asarray(w); v=np.asarray(v); N=len(w)
    a0=np.prod(w**2/v**2)
    b=np.array([np.prod(v[p]**2-w**2)/(v[p]**2*np.prod([v[p]**2-v[q]**2 for q in range(N) if q!=p])) for p in range(N)])
    G=lambda t: a0*t+np.sum(b/v*(1-np.exp(-v*t)))
    I=quad(lambda t: np.exp(-t)/np.sqrt(G(t)),0,np.inf,limit=300)[0]
    return 1.5*np.sum(v-w)-0.75*np.sum(b*v)-alpha/np.sqrt(np.pi)*I
def unpack(p):
    d=np.exp(np.clip(p,-12,7)); c=np.cumsum(d); return c[0::2],c[1::2]   # w1<v1<w2<v2...
def solve_N(alpha,N,p0=None):
    best=None
    starts=[p0] if p0 is not None else []
    import itertools
    base=[np.log([2.5,0.6]+[1.0,2.0]*(N-1)),np.log([1.0,3.0]+[3.0,10.0]*(N-1)),np.log([2.9,0.1]+[0.5,0.5]*(N-1))]
    for s in starts+base:
        def obj(p):
            e=E_N(*unpack(p),alpha)
            return e if np.isfinite(e) else 1e6
        r=minimize(obj,s,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-13,maxiter=8000,maxfev=8000))
        if best is None or r.fun<best.fun: best=r
    return best
if __name__=='__main__':
    from fva import solve0
    rows=[]; p1=None; p2=None
    for a in [0.5,1,2,3,4,5,6,7,8,9,10,11,12]:
        v,w,E1=solve0(a,(3.2+a/2,3))
        warm=np.log([w,v-w,1.2*v-v,0.3*v])
        r=solve_N(a,2,warm if p2 is None else p2); 
        r2=solve_N(a,2,warm)
        if r2.fun<r.fun: r=r2
        p2=r.x; w2,v2=unpack(r.x)
        rows.append((a,E1,r.fun,*w2,*v2,v,w)); print(a,E1,r.fun,E1-r.fun,np.round(w2,3),np.round(v2,3),flush=True)
    np.save('multiN.npy',np.array(rows))
