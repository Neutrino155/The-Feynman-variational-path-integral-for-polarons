import numpy as np, sys
from scipy.special import erfcx
sqpi=np.sqrt(np.pi)
# grids
s=np.linspace(0,np.sqrt(50.0),3001)[1:]; u=s**2; du=2*s*np.gradient(s)      # u in (0,60]
w=np.exp(np.linspace(np.log(1e-5),np.log(1e6),16001)); dw=w*np.gradient(np.log(w))
def Pi_of_K(a,D):
    c=2*a/(3*sqpi)
    Kr=c*np.exp(-u)*u**-1.5*((u/D)**1.5-1)          # K-K0
    P0=c*2*sqpi*(np.sqrt(1-1j*w).real-1)              # analytic part
    out=np.empty_like(w)
    for k in range(0,len(w),2000):
        W=w[k:k+2000,None]
        out[k:k+2000]=((1-np.cos(W*u[None,:]))*(Kr*du)[None,:]).sum(1)
    return P0+out
def D_of_Pi(Pi):
    g=Pi/(w**2*(w**2+Pi))*dw
    out=np.empty_like(u)
    for k in range(0,len(u),500):
        U=u[k:k+500,None]
        out[k:k+500]=u[k:k+500]-(2/np.pi)*((1-np.cos(w[None,:]*U))*g[None,:]).sum(1)
    return out
def energy(a,D,Pi):
    m=1+Pi/w**2
    kin=1.5/np.pi*((np.log(m)+1/m-1)*dw).sum()
    pot=-a/sqpi*(np.exp(-u)*D**-0.5*du).sum()
    # small-u piece (0,u0): D~u
    pot+=-a/sqpi*2*(s[0]-0.5*(s[1]-s[0]))
    return kin+pot
def solve(a,D0=None,iters=200,mix=0.5,tol=1e-9,verbose=False):
    D=u.copy() if D0 is None else D0
    for it in range(iters):
        Pi=Pi_of_K(a,D); Dn=D_of_Pi(Pi)
        ch=np.abs(Dn/D-1).max(); D=mix*Dn+(1-mix)*D
        if verbose: print(it,ch,energy(a,D,Pi_of_K(a,D)),flush=True)
        if ch<tol: break
    Pi=Pi_of_K(a,D)
    return D,Pi,energy(a,D,Pi)
if __name__=='__main__':
    from spectra import vw
    for a in map(float,sys.argv[1:]):
        (v,ww),EFy=vw(a)
        DF=ww**2/v**2*u+(v**2-ww**2)/v**3*(1-np.exp(-v*u))
        PiF=w**2*(v**2-ww**2)/(w**2+ww**2); DFn=D_of_Pi(PiF)
        print('alpha',a,'Feynman',EFy,'check',energy(a,DFn,PiF),np.abs(DFn/DF-1).max(),flush=True)
        D,Pi,E=solve(a,D0=DF,verbose=False,tol=1e-7)
        print('alpha',a,'optimal Gaussian',E,'m*',1+(Pi[:50]/w[:50]**2).mean(),flush=True)
        np.save(f'D_{a}.npy',D)
