import numpy as np
from scipy.optimize import minimize
def kl_nonzero(beta,w0,Om,nmax=200000):
    n=np.arange(1,nmax+1); nu=2*np.pi*n/beta
    r=(nu**2+w0**2)/(nu**2+Om**2)
    return np.sum(r-1-np.log(r))
def kl_zero(beta,w0,mean,r0):
    return 0.5*beta*w0*mean**2+0.5*(r0-1-np.log(r0))
GH_x,GH_w=np.polynomial.hermite_e.hermegauss(48); GH_w=GH_w/GH_w.sum()
class Bound:
    """Quenched (phonon-side) variational bound for the spin-1/2 Holstein dimer.
    Symmetric mode: only its zero mode couples (to N); Q = P with shifted mean sbar and variance ratio r0s, integrated by quadrature.
    Antisymmetric mode: Gaussian with static mean abar, frequency Om_a for nonzero modes, zero-mode variance ratio r0a."""
    def __init__(s,beta,t,w0,g,mu,L=128,ns=4000,seed=1):
        s.beta,s.t,s.w0,s.g,s.mu,s.L=beta,t,w0,g,mu,L
        s.dt=beta/L; s.tau=(np.arange(L)+0.5)*s.dt
        M=L//2-1
        rng=np.random.default_rng(seed)
        s.z0=rng.standard_normal(ns); s.za=rng.standard_normal((ns,M)); s.zb=rng.standard_normal((ns,M))
        s.nu=2*np.pi*np.arange(1,M+1)/beta
        s.C=np.cos(np.outer(s.nu,s.tau)); s.S=np.sin(np.outer(s.nu,s.tau))
    def parts(s,abar,Om,r0a):
        b,w0=s.beta,s.w0
        sd0=np.sqrt(r0a/(b*w0)); sdn=np.sqrt(2*w0/(b*(s.nu**2+Om**2)))
        xa=abar+sd0*s.z0[:,None]+(s.za*sdn)@s.C+(s.zb*sdn)@s.S
        # electron sees diag(g xa, -g xa) + (g xs - mu) 1
        az=s.g*xa; ax=-s.t
        r=np.sqrt(az**2+ax**2); ch=np.cosh(s.dt*r); sh=np.sinh(s.dt*r)/r
        ns=xa.shape[0]; B=np.tile(np.eye(2),(ns,1,1)); lsc=np.zeros(ns)
        E=np.empty((ns,2,2))
        for l in range(s.L):
            E[:,0,0]=ch[:,l]-sh[:,l]*az[:,l]; E[:,1,1]=ch[:,l]+sh[:,l]*az[:,l]
            E[:,0,1]=E[:,1,0]=-sh[:,l]*ax
            B=E@B; nrm=np.abs(B).max(axis=(1,2)); B/=nrm[:,None,None]; lsc+=np.log(nrm)
        tr=B[:,0,0]+B[:,1,1]; de=B[:,0,0]*B[:,1,1]-B[:,0,1]*B[:,1,0]
        return lsc,tr,de
    def ld_given(s,lsc,tr,de,u):
        # 2 ln|1+e^{L}tr+e^{2L}de|, L=lsc+u ; arrays broadcast
        Lg=lsc[:,None]+u[None,:]
        t0=np.zeros_like(Lg); t1=Lg+np.log(np.abs(tr)+1e-300)[:,None]; t2=2*Lg+np.log(np.abs(de)+1e-300)[:,None]
        mx=np.maximum(np.maximum(t0,t1),t2)
        val=np.exp(t0-mx)+np.sign(tr)[:,None]*np.exp(t1-mx)+np.sign(de)[:,None]*np.exp(t2-mx)
        return 2*(mx+np.log(np.abs(val)))
    def omega(s,p,return_samples=False):
        sbar,lr0s,abar,Om,lr0a=p; Om=abs(Om)+1e-6; r0s=np.exp(lr0s); r0a=np.exp(lr0a)
        b,w0,g,mu=s.beta,s.w0,s.g,s.mu
        lsc,tr,de=s.parts(abar,Om,r0a)
        Xs=sbar+np.sqrt(r0s/(b*w0))*GH_x          # zero mode of symmetric coordinate
        u=-b*(g*Xs-mu)
        ld=s.ld_given(lsc,tr,de,u)@GH_w
        Fph=2*np.log(2*np.sinh(b*w0/2))/b
        KL=kl_zero(b,w0,sbar,r0s)+kl_zero(b,w0,abar,r0a)+kl_nonzero(b,w0,Om)
        val=Fph+KL/b-ld.mean()/b
        if return_samples: return val, ld.std()/np.sqrt(len(ld))/b
        return val
    def quenched_P(s):
        return s.omega([0,0,0,s.w0,0],True)
def optimise(beta,t,w0,g,mu,x0,L=128,ns_opt=2000,ns_eval=20000):
    B=Bound(beta,t,w0,g,mu,L=L,ns=ns_opt,seed=1)
    r=minimize(B.omega,x0,method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-6,maxiter=1500,maxfev=1500))
    r=minimize(B.omega,r.x,method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-6,maxiter=1500,maxfev=1500))
    Be=Bound(beta,t,w0,g,mu,L=L,ns=ns_eval,seed=7)
    return r.x, Be.omega(r.x,True), Be.quenched_P()
