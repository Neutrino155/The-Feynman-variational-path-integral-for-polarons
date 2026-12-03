import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from scipy.optimize import least_squares
from scipy.special import ive
w=np.linspace(1e-4,40,6000); dw=w[1]-w[0]
def K(tau,beta):
    t=tau[:,None]; x=w[None,:]
    num=1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta)
    return 2/np.pi*num/(1-np.exp(-x*beta))/x*dw
def spectrum(th,chi0):
    f=1/(1+np.exp(-th[0])); D=f*chi0; Gc=np.exp(th[1]); Oc=th[2]; s=np.exp(th[3])
    drude=D*Gc/(w**2+Gc**2)
    g=np.exp(-(w-Oc)**2/(2*s*s)); g=g/max(np.sum(g)*dw,1e-300)
    inc=(chi0-D)*np.pi/2*g
    return drude+inc, D/Gc+inc[0]
def prior_from_theory(alpha,gamma,beta,chi0):
    from lat_mu import solveF_T1, mu_T1
    J=1/gamma; g2=2*alpha/gamma
    Jp,_=solveF_T1(alpha,gamma,beta,1); x=2*Jp*beta
    D=2*Jp*ive(1,x)/ive(0,x); D=min(D,0.95*chi0)
    mu,_=mu_T1(Jp,alpha,gamma,beta)
    Gc=D/mu if (np.isfinite(mu) and mu>0) else 1.0
    Ep=g2; Ts=0.5/np.tanh(beta/2)
    Oc=max(1.0,2*Ep); s=max(0.3,2*np.sqrt(Ep*Ts))
    f=D/chi0
    return np.array([np.log(f/(1-f)),np.log(Gc),Oc,np.log(s)]), dict(Jp=Jp,mu=mu,D=D)
def fit_map(W,Werr,tau,beta,chi0,th0,psig=(1.0,1.0,None,0.5),use_prior=True):
    Km=K(tau,beta); sig=np.array([psig[0],psig[1],psig[2] if psig[2] else 0.5*max(th0[2],1.0),psig[3]])
    def res(th):
        r=(Km@spectrum(th,chi0)[0]-W)/Werr
        return np.concatenate([r,(th-th0)/sig]) if use_prior else r
    best=None
    for d in [np.zeros(4),np.array([1,0,0,0]),np.array([-1,0,0,0]),np.array([0,1,0,0]),np.array([0,-1,0,0])]:
        r=least_squares(res,th0+d,max_nfev=300)
        if best is None or r.cost<best.cost: best=r
    return best.x, spectrum(best.x,chi0)[1]
if __name__=='__main__':
    rng=np.random.default_rng(3)
    beta=1.0; chi0=1.2; tau=np.concatenate([np.linspace(0.01,0.1,6),np.linspace(0.12,0.5,12)])
    th_prior=np.array([0.0,np.log(0.8),4.0,np.log(1.5)])
    out={'prior':[], 'free':[], 'post':[]}
    for case in range(6):
        th_true=th_prior+rng.normal(0,[0.7,0.7,0.8,0.3])
        rs,mut=spectrum(th_true,chi0); W=K(tau,beta)@rs
        for noise in [3e-3,1e-2]:
            err=noise*W; Wn=W+err*rng.standard_normal(len(W))
            _,mp=fit_map(Wn,err,tau,beta,chi0,th_prior); _,mf=fit_map(Wn,err,tau,beta,chi0,th_prior,use_prior=False)
            mpr=spectrum(th_prior,chi0)[1]
            out['prior'].append(mpr/mut); out['free'].append(mf/mut); out['post'].append(mp/mut)
    for k,v in out.items():
        v=np.array(v); print(k,'median |ln ratio|',round(np.median(np.abs(np.log(v))),3),' max',round(np.max(np.abs(np.log(v))),3))
