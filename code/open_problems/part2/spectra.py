import numpy as np
from scipy.optimize import minimize
from scipy.integrate import quad
# T=0 Feynman v,w
def EF(p,a):
    v,w=p
    if not v>w>0: return 1e9
    f=lambda t: np.exp(-t)/np.sqrt(w**2*t+(v**2-w**2)/v*(1-np.exp(-v*t)))
    return 3/(4*v)*(v-w)**2 - a*v/np.sqrt(np.pi)*quad(f,0,np.inf,limit=400)[0]
def vw(a):
    best=None
    for x0 in [(3.2,2.8),(6,2),(12,1.5),(a*a/2,1.5)]:
        r=minimize(EF,x0,args=(a,),method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=4000))
        if best is None or r.fun<best.fun: best=r
    return best.x, best.fun
# time grid: dense near 0 via u=sqrt(t)
def tgrid(tmax=4000.0,n=400001):
    u=np.linspace(0,np.sqrt(tmax),n); t=u**2; wt=np.gradient(t)
    s1=0.6*tmax; tap=np.where(t<s1,1.0,0.5*(1+np.cos(np.pi*(t-s1)/(tmax-s1))))
    return t,wt*tap
def Sigma_of(t,wt,ImS,Om):
    out=np.empty(len(Om),complex)
    for k in range(0,len(Om),40):
        O=Om[k:k+40,None]
        out[k:k+40]=((np.exp(1j*O*t[None,:])-1)*ImS[None,:]*wt[None,:]).sum(1)/O[:,0]
    return out
def S_from_G(a,t,G):
    return 2*a/(3*np.sqrt(np.pi))*np.exp(-1j*t)*G**-1.5
def fhip(a,Om,t,wt):
    (v,w),E=vw(a)
    G=1j*w**2/v**2*t+(v**2-w**2)/v**3*(1-np.exp(-1j*v*t))
    G[0]=1e-300+0j
    S=S_from_G(a,t,G); S[0]=0
    Sig=Sigma_of(t,wt,S.imag,Om)
    return Sig,(v,w,E)
def sigma(Om,Sig):
    Gam=-Sig.imag; Gam=np.where(Om<1,0,np.maximum(Gam,0))
    return Gam/((Om-Sig.real)**2+Gam**2)
def G_from_sigma(t,Om,dOm,rs):
    # G(t)= i t - (2/pi) int dOm Re s/Om [e^{-iOm t}-1+iOm t]   (f-sum built in; Drude drops out)
    G=1j*t.astype(complex)
    for k in range(0,len(t),20000):
        tt=t[k:k+20000,None]
        G[k:k+20000]-= (2/np.pi)*((rs/Om*dOm)[None,:]*(np.exp(-1j*Om[None,:]*tt)-1+1j*Om[None,:]*tt)).sum(1)
    return G
def selfconsistent(a,Om,t,wt,iters=25,mix=0.5,verbose=False):
    Sig,_=fhip(a,Om,t,wt); rs=sigma(Om,Sig); dOm=np.gradient(Om)
    for it in range(iters):
        G=G_from_sigma(t,Om,dOm,rs); G[0]=1e-300
        S=S_from_G(a,t,G); S[0]=0
        Sig=Sigma_of(t,wt,S.imag,Om); new=sigma(Om,Sig)
        ch=np.abs(new-rs).max()/rs.max(); rs=mix*new+(1-mix)*rs
        if verbose: print(it,ch,flush=True)
        if ch<2e-4: break
    return rs,Sig
