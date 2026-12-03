import numpy as np
from scipy.special import ive
from scipy.optimize import minimize
from scipy.signal import hilbert
from tl import Wit, Om, Wp, dO, pos
from dressed import i0e_ret
def S_of(f):   # f=[f0,f1,f2] symmetric profile
    prof=np.concatenate([f[:0:-1],f,[0]]); prof=np.concatenate([[0],prof])
    return np.sum(np.diff(prof)**2)
def F_GB(f,g,J,beta):
    nB=1/np.expm1(beta); Jt=J*np.exp(-(nB+0.5)*S_of(f)); x=2*beta*Jt
    return -(np.log(ive(0,x))+x)/beta+f[0]**2+2*np.sum(f[1:]**2)-2*g*f[0], Jt
def opt_profile(g,J,beta,L=3):
    best=None
    for f0 in np.linspace(0,g,9):
        r=minimize(lambda p:F_GB(p,g,J,beta)[0],np.array([f0]+[0.2*f0]*(L-1)),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-10,maxiter=3000))
        if best is None or r.fun<best.fun: best=r
    return best.x, F_GB(best.x,g,J,beta)[1]
def ivec(n,W):
    W=np.asarray(W,complex); return ive(n,W)*np.exp(np.abs(W.real)-W)    # e^{-W} I_n(W)
def coherent_kernel(f,g,W):
    # int dq/2pi (2-2cos2q) R(q)^2 e^{-W(1-cos q)},  R=c0+2 sum_l c_l cos(lq)
    c=np.array([g-f[0]]+[-x for x in f[1:]]); L=len(c)
    # Fourier coeffs of R: R = sum_{n=-L+1}^{L-1} r_n e^{inq}, r_0=c0, r_{+-l}=c_l
    r={0:c[0]}
    for l in range(1,L): r[l]=c[l]; r[-l]=c[l]
    R2={}
    for a,va in r.items():
        for b,vb in r.items(): R2[a+b]=R2.get(a+b,0)+va*vb
    # multiply by (2 - e^{2iq} - e^{-2iq})
    T={}
    for n,v in R2.items():
        T[n]=T.get(n,0)+2*v; T[n+2]=T.get(n+2,0)-v; T[n-2]=T.get(n-2,0)-v
    return sum(v*ivec(abs(n),W) for n,v in T.items())
def solve(alpha,T,J=1.0,tmax=80.0,dt=0.01,it=80,mix=0.4,project=False,L=3):
    g=np.sqrt(2*alpha*J); beta=1/T; nB=1/np.expm1(beta)
    f,Jt=opt_profile(g,J,beta,L); S=S_of(f)
    x=2*Jt*beta; chi_coh=2*Jt*ive(1,x)/ive(0,x)
    t=np.arange(0,tmax,dt); D=(nB+1)*np.exp(-1j*t)+nB*np.exp(1j*t)
    Phi=S*((2*nB+1)*(1-np.cos(t))+1j*np.sin(t)); Pinf=S*(2*nB+1)
    win=np.exp(-(t/tmax*6)**2); Nf=2**17; wf=2*np.pi*np.fft.fftfreq(Nf,dt); o=np.argsort(wf)
    def ft(C):
        Cp=np.zeros(Nf,complex); Cp[:len(C)]=C; Cp[0]*=0.5
        F=np.fft.ifft(Cp)*Nf*dt; return np.interp(Wp,wf[o],2*np.real(F[o]))
    resig=chi_coh*0.5/(Wp**2+0.25)+1e-6
    P=(f[0]/g)**2 if project else 1.0
    for k in range(it):
        W=Wit(t,resig,beta)
        v2=1/np.pi*np.sum(Wp/np.tanh(beta*Wp/2)*resig*dO)
        v2c=v2*min(1.0,chi_coh/max(np.sum(resig)*dO*2/np.pi,1e-12))
        Cc=v2c*D*coherent_kernel(f,g,W)*win
        Sinc_w=P*ft(2*J*J*i0e_ret(W)*(np.exp(-Phi)-np.exp(-Pinf))*win)
        Whop=0.25*np.interp(0,Wp,Sinc_w)
        Gc=-np.expm1(-beta*Wp)*ft(Cc)/(2*Wp*chi_coh)+2*max(Whop,0)
        Gc=np.maximum(np.interp(np.abs(Om),Wp,Gc),1e-8)
        ReS=np.imag(hilbert(Gc)); sc=chi_coh*Gc/((Om-ReS)**2+Gc**2)
        si=-np.expm1(-beta*Wp)*Sinc_w/(2*Wp)
        new=sc[pos]+np.maximum(si,0); dl=np.max(np.abs(new-resig))/np.max(new)
        resig=mix*new+(1-mix)*resig
        if dl<1e-4: break
    i0=np.argmin(np.abs(Om)); mu_c=chi_coh/Gc[i0]; mu_i=np.interp(0,Wp,si)
    return dict(mu=mu_c+mu_i,mu_coh=mu_c,mu_inc=mu_i,f=f,g=g,Jt=Jt,S=S,chi_coh=chi_coh,chi_tot=np.sum(resig)*dO*2/np.pi,resig=resig,iters=k+1)
if __name__=='__main__':
    import sys
    from bench2 import W_tau
