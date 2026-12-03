import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from scipy.special import ive
from scipy.signal import hilbert
from lat_mu import solveF_T1
# grids
Om=np.linspace(-40,40,2**13+1)[:-1]; dO=Om[1]-Om[0]; pos=Om>0; Wp=Om[pos]
def Wit(t,resig,beta):
    e=np.exp(-beta*Wp); f1=resig/Wp/(1-e); f2=resig*e/Wp/(1-e)
    A=2/np.pi*np.sum((f1+f2))*dO
    dt=t[1]-t[0]; N=int(round(2*np.pi/(dO*dt)))
    # sum_w f(w) e^{-i w t} with w = Wp[0]+m*dO
    p1=np.zeros(N,complex); p1[:len(Wp)]=f1; p2=np.zeros(N,complex); p2[:len(Wp)]=f2
    tt=2*np.pi*np.arange(N)/(N*dO)
    S1=np.fft.fft(p1)*np.exp(-1j*Wp[0]*tt); S2=np.conj(np.fft.fft(np.conj(p2)))*np.exp(1j*Wp[0]*tt)
    Wv=A-2/np.pi*(S1+S2)*dO
    return np.interp(t,tt,Wv.real)+1j*np.interp(t,tt,Wv.imag)
def phi4(a):
    # 4 e^{-a} I1(a)/a for complex a (Re a>=0): ive scales by e^{-|Re a|}
    a=np.asarray(a,complex); small=np.abs(a)<1e-8
    val=4*ive(1,a)*np.exp(np.abs(a.real)-a)/np.where(small,1,a)
    return np.where(small,2.0+0j,val)
def solve(alpha,T,gamma=1.0,tmax=80.0,dt=0.01,it=40,mix=0.5,verbose=False,chi0_override=None):
    J=1/gamma; g2=2*alpha/gamma; beta=1/T; nB=1/np.expm1(beta)
    Jp,_=solveF_T1(alpha,gamma,beta,1); x=2*Jp*beta
    chi0=2*Jp*ive(1,x)/ive(0,x)         # f-sum weight = jump rate of the variational loop walk (Hellmann-Feynman)
    if chi0_override is not None: chi0=chi0_override
    t=np.arange(0,tmax,dt)
    D=(nB+1)*np.exp(-1j*t)+nB*np.exp(1j*t)
    # initial sigma: Drude with FVA-like width
    G0=0.5; resig=chi0*G0/(Wp**2+G0**2)
    hist=[]
    for k in range(it):
        W=Wit(t,resig,beta)
        v2=1/np.pi*np.sum(Wp/np.tanh(beta*Wp/2)*resig*dO)
        C=g2*v2*D*phi4(W)*np.exp(-(t/tmax*6)**2)       # gentle window for finite tmax
        # Ctilde(Omega)=int_{-inf}^{inf} e^{iOt}C(t) = 2 Re int_0^inf e^{iOt}C(t)  (C(-t)=C(t)*)
        Nf=2**17; Cp=np.zeros(Nf,complex); Cp[:len(C)]=C; Cp[0]*=0.5
        F=np.fft.ifft(Cp)*Nf*dt                      # sum_t e^{+i w t} C(t) dt
        wf=2*np.pi*np.fft.fftfreq(Nf,dt)
        o=np.argsort(wf); Ct=np.interp(Wp,wf[o],2*np.real(F[o]))
        Gam_p=-np.expm1(-beta*Wp)*Ct/(2*Wp*chi0)
        Gam=np.interp(np.abs(Om),Wp,Gam_p)
        Gam=np.maximum(Gam,1e-8)
        ReS=np.imag(hilbert(Gam))
        new=chi0*Gam/((Om-ReS)**2+Gam**2)
        dlt=np.max(np.abs(new[pos]-resig))/np.max(resig)
        resig=mix*new[pos]+(1-mix)*resig
        mu=chi0/Gam[np.argmin(np.abs(Om))]
        hist.append(mu)
        if verbose: print(k,'mu',round(mu,5),'v2',round(v2,4),'change',round(dlt,5),flush=True)
        if dlt<1e-4: break
    return dict(mu=mu,resig=resig,Gam=Gam_p,chi0=chi0,Jp=Jp,v2=v2,hist=hist,W=W,t=t)
if __name__=='__main__':
    r=solve(0.25,1.0,verbose=True)
