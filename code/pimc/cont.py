import numpy as np
from scipy.signal import hilbert
from scipy.optimize import least_squares
Om=np.linspace(-60,60,2**14+1)[:-1]; dO=Om[1]-Om[0]; pos=Om>0
def kernel(tau,beta):
    w=Om[pos][None,:]; t=tau[:,None]
    e=np.exp(-beta*w)
    br=((1-np.exp(-w*t))+e*(1-np.exp(w*t)))/(1-e) if False else (np.cosh(beta*w/2)-np.cosh(w*(beta/2-t)))/np.sinh(beta*w/2)
    return 2/np.pi*br/w*dO
def kernel_stable(tau,beta):
    w=Om[pos][None,:]; t=tau[:,None]
    # (cosh(bw/2)-cosh(w(b/2-t)))/sinh(bw/2) = [1 - e^{-wt} - e^{-w(b-t)} + e^{-wb}]/(1-e^{-wb})
    num=1-np.exp(-w*t)-np.exp(-w*(beta-t))+np.exp(-w*beta)
    return 2/np.pi*num/(1-np.exp(-w*beta))/w*dO
def basis(centers,width):
    B=[np.exp(-(Om-c)**2/(2*width**2))+np.exp(-(Om+c)**2/(2*width**2)) for c in centers]
    return np.array(B)
def sigma_from_gamma(Gam,chi0):
    ReS=np.imag(hilbert(Gam))      # H[Gamma]
    return chi0*Gam/((Om-ReS)**2+Gam**2), ReS
def W_model(a,B,chi0,K):
    Gam=a@B+1e-9; rs,_=sigma_from_gamma(Gam,chi0)
    return K@rs[pos]
def fit(W,Werr,tau,beta,chi0,centers=None,width=0.5,lam=1e-2,x0=None):
    centers=np.arange(0,15.01,0.5) if centers is None else centers
    B=basis(centers,width); K=kernel_stable(tau,beta)
    def res(p):
        a=np.exp(p); r=(W_model(a,B,chi0,K)-W)/Werr
        return np.concatenate([r,np.sqrt(lam)*np.diff(p)])
    p0=np.log(np.full(len(centers),0.5)) if x0 is None else x0
    out=least_squares(res,p0,method='trf',max_nfev=400)
    a=np.exp(out.x); Gam=a@B; rs,ReS=sigma_from_gamma(Gam,chi0)
    i0=np.argmin(np.abs(Om)); return dict(mu=chi0/Gam[i0],Gam=Gam,sig=rs,a=a,x=out.x,chi2=np.sum(out.fun[:len(W)]**2)/len(W))
if __name__=='__main__':
    # synthetic test: Gamma = Drude-ish + incoherent bump
    beta=2.0; chi0=1.2; tau=np.linspace(0,beta,33)[1:-1]
    Gtrue=0.6*np.exp(-Om**2/2/0.8**2)+1.5*(np.exp(-(Om-4)**2/2)+np.exp(-(Om+4)**2/2))
    rs,_=sigma_from_gamma(Gtrue,chi0); K=kernel_stable(tau,beta); W=K@rs[pos]
    rng=np.random.default_rng(0)
    for rel in [1e-3,3e-3]:
        err=rel*W+1e-4; Wn=W+err*rng.standard_normal(len(W))
        f=fit(Wn,err,tau,beta,chi0); print('noise',rel,'mu fit',round(f['mu'],4),'true',round(chi0/Gtrue[np.argmin(abs(Om))],4),'chi2/n',round(f['chi2'],2))
    print('f-sum check',(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(rs,Om)/2,'pi/2*chi0',np.pi/2*chi0)
