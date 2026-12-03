import numpy as np
from fva import solveT, Sigma_direct, tgrid, Gt_real, mu_contour
def G_from_sigma(W,resig,beta,t,Wext=None):
    # extend with Re sigma ~ c/W^2 tail
    c=resig[-1]*W[-1]**2
    We=np.logspace(np.log10(W[-1]*1.01),np.log10(3000),400)
    Wall=np.concatenate([W,We]); Rall=np.concatenate([resig,c/We**2])
    w=np.gradient(Wall)
    a=beta*Wall/2
    G=np.zeros(len(t),complex)
    for i0 in range(0,len(t),2000):
        tt=t[i0:i0+2000][:,None]
        # [cosh a - cosh(a - i W t)]/sinh a  computed stably
        e=np.exp(-2*a)
        br=((1-np.exp(-1j*Wall*tt))+e*(1-np.exp(1j*Wall*tt)))/(1-e)
        G[i0:i0+2000]=2/np.pi*np.sum(Rall/Wall*br*w,axis=1)
    return G
def S_from_G(G,t,beta,alpha):
    lg=np.log(np.abs(G))+1j*np.unwrap(np.angle(G))
    D=np.cosh(beta/2-1j*t)/np.sinh(beta/2)
    return 2*alpha/(3*np.sqrt(np.pi))*D*np.exp(-1.5*lg)
def Sigma_from_S(S,t,wt,W):
    ImS=S.imag*wt
    return np.array([np.sum((np.exp(1j*O*t)-1)*ImS)/O for O in W])
def run(alpha,beta,W,it=12,mix=0.5,Tmax=150,dt=0.005):
    v,w,_=solveT(alpha,beta,(4,3))
    t,wt=tgrid(Tmax,dt)
    S0=Sigma_direct(W,v,w,beta,[(alpha,1.0)],Tmax=Tmax,dt=dt)
    sig=1j/(W-S0); hist=[sig.copy()]
    Gtr=Gt_real(t,v,w,beta)
    for k in range(it):
        G=G_from_sigma(W,sig.real,beta,t)
        S=S_from_G(G,t,beta,alpha)
        Sg=Sigma_from_S(S,t,wt,W)
        new=1j/(W-Sg)
        diff=np.max(np.abs(new-sig))
        sig=mix*new+(1-mix)*sig; hist.append(sig.copy())
        print(k,'max change',diff,'Gamma(0)~',-Sg[0].imag,'f-sum',(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(sig.real,W),flush=True)
    return v,w,S0,sig,G,Gtr,t
if __name__=='__main__':
    import sys
    a=float(sys.argv[1]); b=float(sys.argv[2])
    W=np.linspace(0.02,40,1000)
    v,w,S0,sig,G,Gtr,t=run(a,b,W)
    np.save(f'thornber_{a}_{b}.npy',dict(W=W,S0=S0,sig=sig,v=v,w=w,G=G[::20],Gtr=Gtr[::20],t=t[::20],a=a,b=b),allow_pickle=True)
