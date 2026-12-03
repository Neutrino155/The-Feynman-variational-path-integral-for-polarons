import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from fva import solve0
def E_bip(v,w,Om,alpha,eta):
    U=np.sqrt(2)*alpha/(1-eta); Om=max(Om,1e-7)
    GR=lambda u: 0.5*((w/v)**2*u+(v*v-w*w)/v**3*(1-np.exp(-v*u)))
    Gs=lambda u: GR(u)-np.expm1(-Om*u)/(2*Om)
    Gc=lambda u: GR(u)+(1+np.exp(-Om*u))/(2*Om)
    f=lambda u: np.exp(-u)*(Gs(u)**-0.5+Gc(u)**-0.5)
    B=2*alpha/np.sqrt(np.pi)*(quad(f,0,1,limit=200)[0]+quad(f,1,60,limit=200)[0])
    return 3*(v-w)**2/(4*v)+0.75*Om+U*np.sqrt(2*Om/np.pi)-B
def solve_bip(alpha,eta,x0=None):
    best=None
    starts=[x0] if x0 is not None else []
    starts+= [np.log([1.0,3.0,10.0]),np.log([1.0,0.3*alpha**2,0.3*alpha**2]),np.log([2.0,1.0,1.0])]
    for p0 in starts:
        f=lambda p: (lambda d,w,Om: E_bip(d+w,w,Om,alpha,eta))(*np.exp(p))
        r=minimize(lambda p: f(p) if np.all(np.isfinite(p)) and np.exp(p[2])<1e4 else 1e9,p0,method='Nelder-Mead',options=dict(xatol=1e-8,fatol=1e-11,maxiter=4000))
        if best is None or r.fun<best.fun: best=r
    return best
if __name__=='__main__':
    for a in [5,7,9]:
        Ep=solve0(a,(3.2+a/2,3))[2]
        for eta in [0.0,0.05,0.1]:
            r=solve_bip(a,eta); d,w,Om=np.exp(r.x)
            print(a,eta,'Ebip',round(r.fun,4),'2Ep',round(2*Ep,4),'diff',round(r.fun-2*Ep,4),'v,w,Om',round(d+w,3),round(w,3),round(Om,3))
