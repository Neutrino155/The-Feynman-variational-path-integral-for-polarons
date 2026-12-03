import numpy as np
from scipy.special import ive
from scipy.optimize import minimize_scalar
from scipy.signal import hilbert
from tl import Wit, phi4, Om, Wp, dO, pos
def f_opt(g,J,beta,dim=1,Nring=None):
    nB=1/np.expm1(beta)
    def F(f):
        Jt=J*np.exp(-f*f*(2*nB+1)); x=2*beta*Jt
        if Nring is not None:
            k=2*np.pi*np.arange(Nring)/Nring; return -np.log(np.mean(np.exp(x*np.cos(k))))/beta+f*f-2*g*f
        return -dim*(np.log(ive(0,x))+x)/beta+f*f-2*g*f
    fs=np.linspace(0,g,401); vals=[F(x) for x in fs]; i=int(np.argmin(vals))
    r=minimize_scalar(F,bounds=(fs[max(i-1,0)],fs[min(i+1,400)]),method='bounded')
    return r.x, J*np.exp(-r.x**2*(2*nB+1))
def i0e_ret(a):
    a=np.asarray(a,complex); return ive(0,a)*np.exp(np.abs(a.real)-a)
def solve(alpha,T,gP=0.0,wP=1.0,J=1.0,tmax=80.0,dt=0.01,it=80,mix=0.4,verbose=False,f_fixed=None,project=False,deph_freq=False,chi_target=None,dim=1,Nring=None):
    g2=2*dim*alpha*J; g=np.sqrt(g2); beta=1/T; nB=1/np.expm1(beta)
    f,Jt=f_opt(g,J,beta,dim,Nring) if f_fixed is None else (f_fixed,J*np.exp(-f_fixed**2*(2*nB+1)))
    gr2=(g-f)**2
    x=2*Jt*beta; chi_coh=2*Jt*ive(1,x)/ive(0,x)
    if Nring is not None:
        kr=2*np.pi*np.arange(Nring)/Nring; wk=np.exp(x*np.cos(kr)); chi_coh=np.sum(2*Jt*np.cos(kr)*wk)/np.sum(wk)
        qr=kr
        def K4(W): return np.mean([4*np.sin(q)**2*np.exp(-W*(1-np.cos(q))) for q in qr],axis=0)
        def R0(W): return np.mean([np.exp(-W*(1-np.cos(q))) for q in qr],axis=0)
    else:
        K4=phi4; R0=i0e_ret
    t=np.arange(0,tmax,dt); D=(nB+1)*np.exp(-1j*t)+nB*np.exp(1j*t)
    nP=1/np.expm1(beta*wP); DP=(nP+1)*np.exp(-1j*wP*t)+nP*np.exp(1j*wP*t)
    kk=np.linspace(-np.pi,np.pi,4001); wk=np.exp(2*beta*Jt*np.cos(kk)); c4=np.sum(np.cos(kk)**4*wk)/np.sum(wk)
    gPt2=gP**2*np.exp(-2*f*f*(2*nB+1))          # zero-phonon Holstein factor on the bond operator (both ends)
    qg=2*np.pi*(np.arange(128)+0.5)/128-np.pi
    Vq=np.array([64*np.sum(np.cos(kk+q/2)**4*wk)/np.sum(wk)*np.sin(q/2)**2 for q in qg])
    def VPk(W): return (np.exp(-np.outer(W,1-np.cos(qg)))@Vq)/len(qg)
    Phi=2*f*f*((2*nB+1)*(1-np.cos(t))+1j*np.sin(t)); Pinf=2*f*f*(2*nB+1)
    win=np.exp(-(t/tmax*6)**2)
    Nf=2**17; wf=2*np.pi*np.fft.fftfreq(Nf,dt); o=np.argsort(wf)
    def ft(C):
        Cp=np.zeros(Nf,complex); Cp[:len(C)]=C; Cp[0]*=0.5
        F=np.fft.ifft(Cp)*Nf*dt; return np.interp(Wp,wf[o],2*np.real(F[o]))
    # initial guess: coherent Drude + nothing
    resig=chi_coh*0.5/(Wp**2+0.25)
    hist=[]
    for k in range(it):
        W=Wit(t,resig,beta)
        v2=1/np.pi*np.sum(Wp/np.tanh(beta*Wp/2)*resig*dO)
        # coherent channel: residual coupling, band Jt; vertex scales with Jt^2 relative to J^2 (<v^2> of coherent part)
        v2c=v2*min(1.0,chi_coh/max(np.sum(resig)*dO*2/np.pi,1e-12))
        Cc=(gr2*v2c*D*K4(W)+gPt2*Jt**2*DP*VPk(W))*R0(W)**(dim-1)*win
        SP=2*gP**2*DP*np.exp(-Phi)*R0(W)**dim*win
        Sinc=2*J*J*R0(W)**dim*(np.exp(-Phi)-np.exp(-Pinf))*win
        Sinc_w=ft(Sinc); SP_w=ft(SP)
        P=(f/g)**2 if (project and g>0) else 1.0
        Sinc_w=P*Sinc_w
        if chi_target is not None:
            si0=-np.expm1(-beta*Wp)*Sinc_w/(2*Wp); chi_inc=np.sum(np.maximum(si0,0))*dO*2/np.pi
            Sinc_w=Sinc_w*max(chi_target-chi_coh,0)/max(chi_inc,1e-12)
        Sinc_w=Sinc_w+SP_w
        Whop=0.5*np.interp(0,Wp,Sinc_w)/2          # per-direction incoherent hopping rate
        if deph_freq:
            shape=Sinc_w*(-np.expm1(-beta*Wp))/(beta*Wp); shape=shape/max(np.interp(0,Wp,shape),1e-300)
            deph=2*max(Whop,0)*np.maximum(shape,0)
        else:
            deph=2*max(Whop,0)
        Gc=-np.expm1(-beta*Wp)*ft(Cc)/(2*Wp*chi_coh)+deph
        Gc=np.maximum(np.interp(np.abs(Om),Wp,Gc),1e-8)
        ReS=np.imag(hilbert(Gc)); sc=chi_coh*Gc/((Om-ReS)**2+Gc**2)
        # incoherent channel
        si=-np.expm1(-beta*Wp)*Sinc_w/(2*Wp)
        new=sc[pos]+np.maximum(si,0)
        dl=np.max(np.abs(new-resig))/np.max(new)
        resig=mix*new+(1-mix)*resig
        i0=np.argmin(np.abs(Om)); mu_c=chi_coh/Gc[i0]; mu_i=np.interp(0,Wp,si)
        sP=-np.expm1(-beta*Wp)*SP_w/(2*Wp); mu_P=np.interp(0,Wp,np.maximum(sP,0))
        hist.append(mu_c+mu_i)
        if verbose: print(k,'mu coh',round(mu_c,5),'mu inc',round(mu_i,5),'chg',round(dl,5),flush=True)
        if dl<1e-4: break
    chi_tot=np.sum(resig)*dO*2/np.pi
    return dict(mu_P=mu_P,Om=Wp,sc=sc[pos],si=np.maximum(si,0),mu=mu_c+mu_i,mu_coh=mu_c,mu_inc=mu_i,f=f,g=g,Jt=Jt,chi_coh=chi_coh,chi_tot=chi_tot,resig=resig,hist=hist,iters=k+1)
if False:
    for a,T in [(0.25,1.0),(2.0,1.0)]:
        r=solve(a,T)
        print(a,T,'f/g',round(r['f']/r['g'],3),'Jt',round(r['Jt'],4),'mu',round(r['mu'],4),'(coh',round(r['mu_coh'],4),'inc',round(r['mu_inc'],4),') chi tot',round(r['chi_tot'],4),'iters',r['iters'])
