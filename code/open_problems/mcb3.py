import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import minimize
import mcb2
from mcb2 import kl_zero, kl_nonzero, GH_x, GH_w
class BoundSym(mcb2.Bound):
    """Symmetry-restored bound: Z = 2 Z_+, Z_+ = E_P[e^S 1{X_a>0}] bounded with Q whose antisymmetric zero mode is truncated to X_a>0."""
    def parts_sym(s,abar,Om,r0a):
        b,w0=s.beta,s.w0
        sig=np.sqrt(r0a/(b*w0)); sdn=np.sqrt(2*w0/(b*(s.nu**2+Om**2)))
        a0=-abar/sig; Pa=ndtr(a0)
        u=ndtr(s.z0)
        X0=abar+sig*ndtri(np.clip(Pa+u*(1-Pa),1e-300,1-1e-16))
        xa=X0[:,None]+(s.za*sdn)@s.C+(s.zb*sdn)@s.S
        # KL of truncated normal zero mode vs P zero mode N(0,1/(b w0))
        lam=np.exp(-a0**2/2)/np.sqrt(2*np.pi)/max(1-Pa,1e-300)
        mean=abar+sig*lam; var=sig**2*(1+a0*lam-lam**2)
        sP2=1/(b*w0)
        KL0=(-np.log(sig*max(1-Pa,1e-300)*np.sqrt(2*np.pi)) - (var+(sig*lam)**2)/(2*sig**2)
             + 0.5*np.log(2*np.pi*sP2) + (var+mean**2)/(2*sP2))
        return xa,KL0
    def omega(s,p,return_samples=False):
        sbar,lr0s,abar,Om,lr0a=p; Om=abs(Om)+1e-6; r0s=np.exp(lr0s); r0a=np.exp(lr0a)
        b,w0,g,mu=s.beta,s.w0,s.g,s.mu
        xa,KL0=s.parts_sym(abar,Om,r0a)
        az=g*xa; ax=-s.t
        r=np.sqrt(az**2+ax**2); ch=np.cosh(s.dt*r); sh=np.sinh(s.dt*r)/r
        ns=xa.shape[0]; B=np.tile(np.eye(2),(ns,1,1)); lsc=np.zeros(ns); E=np.empty((ns,2,2))
        for l in range(s.L):
            E[:,0,0]=ch[:,l]-sh[:,l]*az[:,l]; E[:,1,1]=ch[:,l]+sh[:,l]*az[:,l]; E[:,0,1]=E[:,1,0]=-sh[:,l]*ax
            B=E@B; nrm=np.abs(B).max(axis=(1,2)); B/=nrm[:,None,None]; lsc+=np.log(nrm)
        tr=B[:,0,0]+B[:,1,1]; de=-2*lsc   # log det(B_normalised): each slice has det 1 exactly
        Xs=sbar+np.sqrt(r0s/(b*w0))*GH_x; u=-b*(g*Xs-mu)
        ld=s.ld_given(lsc,tr,de,u)@GH_w
        Fph=2*np.log(2*np.sinh(b*w0/2))/b
        KL=kl_zero(b,w0,sbar,r0s)+KL0+kl_nonzero(b,w0,Om)
        val=Fph+KL/b-ld.mean()/b-np.log(2)/b
        if return_samples: return val, ld.std()/np.sqrt(len(ld))/b
        return val
def optimise_sym(beta,t,w0,g,mu,x0,L=128,ns_opt=2000,ns_eval=20000):
    B=BoundSym(beta,t,w0,g,mu,L=L,ns=ns_opt,seed=1)
    r=minimize(B.omega,x0,method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-6,maxiter=1500,maxfev=1500))
    r=minimize(B.omega,r.x,method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-6,maxiter=1500,maxfev=1500))
    Be=BoundSym(beta,t,w0,g,mu,L=L,ns=ns_eval,seed=7)
    return r.x, Be.omega(r.x,True)
if __name__=="__main__":
    from ed import exact_grand
    beta=float(sys.argv[1]); g=float(sys.argv[2]); t=w0=1.0
    mu=-2*g**2/w0
    ex,N=exact_grand(beta,t,w0,g,mu)
    best=None
    for a0 in [0.3, np.sqrt(2)*g]:
        x,(v,e)=optimise_sym(beta,t,w0,g,mu,[-2*g/w0,0.0,a0,w0,0.0])
        if best is None or v<best[1]: best=(x,v,e)
    x,v,e=best
    print(f"SYM g={g} beta={beta} exact={ex:.5f} bound={v:.5f}+-{e:.5f} gap={v-ex:.5f} params={np.round(x,3)}",flush=True)
