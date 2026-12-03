"""Self-consistent (Thornber-type) closure for Holstein-Peierls polarons on anisotropic 2D/3D lattices.
Cartesian axes (b, c, a); lengths in units of the lattice constant along each axis. Energies in units of hbar*omega_H."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import hilbert
from tl import Wit, Om, Wp, dO, pos
class Lattice:
    def __init__(self,prim,bonds):
        # prim: list of primitive vectors (cartesian, units of lattice lengths); bonds: list of (name, n-vector in primitive coords, J, gP, family)
        self.P=np.array(prim,float); self.d=len(prim); self.bonds=bonds
        self.vec=[np.array(n)@self.P for _,n,_,_,_ in bonds]          # cartesian bond vectors (3 comps)
        self.fams=sorted(set(b[4] for b in bonds))
    def kgrid(self,N):
        k1=2*np.pi*(np.arange(N)+0.5)/N-np.pi
        return np.stack(np.meshgrid(*([k1]*self.d),indexing='ij'),-1).reshape(-1,self.d)   # primitive phases kappa_i = k.a_i
    def phase(self,kap,n): return kap@np.array(n,float)
def band(lat,kap,Js):
    e=np.zeros(len(kap)); v=np.zeros((len(kap),3)); m=np.zeros((len(kap),3))
    for (nm,n,J,gP,fam),vec,Jt in zip(lat.bonds,lat.vec,Js):
        ph=lat.phase(kap,n); e+=-2*Jt*np.cos(ph); v+=2*Jt*np.sin(ph)[:,None]*vec[None]; m+=2*Jt*np.cos(ph)[:,None]*vec[None]**2
    return e,v,m
def f_opt(lat,g,beta,kap):
    nB=1/np.expm1(beta)
    def F(f):
        r=np.exp(-f*f*(2*nB+1)); e,_,_=band(lat,kap,[b[2]*r for b in lat.bonds])
        em=e.min(); return em-np.log(np.mean(np.exp(-beta*(e-em))))/beta+f*f-2*g*f
    fs=np.linspace(0,g,301); vals=[F(x) for x in fs]; i=int(np.argmin(vals))
    r=minimize_scalar(F,bounds=(fs[max(i-1,0)],fs[min(i+1,300)]),method='bounded'); return r.x
def solve(lat,EH,T,wP,tmax=600.0,dt=0.05,it=60,mix=0.4,Nk=48,Nq=32,verbose=False,dirs=(0,1,2),no_deph=False,no_assist=False,free_phi=False):
    g=np.sqrt(EH); beta=1/T; nB=1/np.expm1(beta); nP=1/np.expm1(beta*wP)
    kap=lat.kgrid(Nk); f=f_opt(lat,g,beta,kap); red=np.exp(-f*f*(2*nB+1))
    Jt=[b[2]*red for b in lat.bonds]
    e,v,m=band(lat,kap,Jt); w=np.exp(-beta*(e-e.min())); w/=w.sum()
    chi=np.array([np.sum(w*m[:,a]) for a in range(3)])             # f-sum (inverse mass) per direction
    dirs=[a for a in dirs if chi[a]>1e-12]
    # vertices on q grid: V_H[a](q)=<(v_a(k)-v_a(k+q))^2>, V_P[a](q)=sum_bonds 4 gP~^2 <cos^2((k+q/2).d)(dv_a)^2>
    qk=lat.kgrid(Nq); VH=np.zeros((len(dirs),len(qk))); VP=np.zeros((len(dirs),len(qk)))
    gPt2=[b[3]**2*np.exp(-2*f*f*(2*nB+1)) for b in lat.bonds]
    # k+q velocities via band evaluated at shifted phases
    for iq,q in enumerate(qk):
        _,vq,_=band(lat,kap+q[None],Jt); dv=v-vq
        for ia,a in enumerate(dirs):
            dv2=dv[:,a]**2; VH[ia,iq]=np.sum(w*dv2)
            s=0.0
            for (nm,n,J,gP,fam),gp2 in zip(lat.bonds,gPt2):
                if gP==0: continue
                ph=lat.phase(kap,n)+0.5*lat.phase(q[None],n); s+=4*gp2*np.sum(w*np.cos(ph)**2*dv2)
            VP[ia,iq]=s
    # closure families: 1-cos(q.d) per bond vector, grouped by family
    cq=np.array([1-np.cos(lat.phase(qk,b[1])) for b in lat.bonds])  # (nbonds, Nq)
    fam_of=[b[4] for b in lat.bonds]
    t=np.arange(0,tmax,dt); D=(nB+1)*np.exp(-1j*t)+nB*np.exp(1j*t); DP=(nP+1)*np.exp(-1j*wP*t)+nP*np.exp(1j*wP*t)
    Phi=2*f*f*((2*nB+1)*(1-np.cos(t))+1j*np.sin(t)); Pinf=2*f*f*(2*nB+1); win=np.exp(-(t/tmax*6)**2)
    Nf=2**17; wf=2*np.pi*np.fft.fftfreq(Nf,dt); o=np.argsort(wf)
    def ft(C):
        Cp=np.zeros(Nf,complex); Cp[:len(C)]=C; Cp[0]*=0.5
        F=np.fft.ifft(Cp)*Nf*dt; return np.interp(Wp,wf[o],2*np.real(F[o]))
    vec=np.array(lat.vec)
    resig={a:chi[a]*0.5/(Wp**2+0.25) for a in dirs}
    for k in range(it):
        Wd={a:Wit(t,resig[a],beta) for a in dirs}
        for a in (0,1,2): Wd.setdefault(a,np.zeros_like(t,dtype=complex))
        # family weights from directional displacements: X_a^2 = sum_bonds d_a^2 w_fam
        wf_={}
        if 'd' in lat.fams: wf_['d']=Wd[1]/ (sum(vec[i,1]**2 for i in range(len(vec)) if fam_of[i]=='d'))
        else: wf_['d']=0*t
        if 'i' in lat.fams: wf_['i']=Wd[2]/(sum(vec[i,2]**2 for i in range(len(vec)) if fam_of[i]=='i'))
        else: wf_['i']=0*t
        rest=Wd[0]-sum(vec[i,0]**2*wf_[fam_of[i]] for i in range(len(vec)) if fam_of[i] in ('d','i'))
        wf_['b']=rest/sum(vec[i,0]**2 for i in range(len(vec)) if fam_of[i]=='b')
        # chunked q sums
        SH=np.zeros((len(dirs),len(t)),complex); SPq=np.zeros((len(dirs),len(t)),complex); R=np.zeros(len(t),complex)
        for s0 in range(0,len(t),1500):
            sl=slice(s0,min(s0+1500,len(t))); X=np.zeros((sl.stop-sl.start,len(qk)),complex)
            for i in range(len(lat.bonds)): X+=np.outer(wf_[fam_of[i]][sl],cq[i])
            E=np.exp(-X); R[sl]=E.mean(1); SH[:,sl]=(E@VH.T).T/len(qk); SPq[:,sl]=(E@VP.T).T/len(qk)
        X0=ft(R*(np.exp(-Phi)-np.exp(-Pinf))*win)[0]; XP0=ft(R*DP*np.exp(-Phi)*win)[0]
        deph=0.0 if no_deph else max(sum(b[2]**2*X0+b[3]**2*XP0 for b in lat.bonds),0)
        dl=0; out={}
        for ia,a in enumerate(dirs):
            Cc=((g-f)**2*D*SH[ia]+DP*SPq[ia])*win
            Sinc=2*sum(b[2]**2*vec[i,a]**2 for i,b in enumerate(lat.bonds))*R*(np.exp(-Phi)-np.exp(-Pinf))*win
            SPa=(0 if no_assist else 1)*2*sum(b[3]**2*vec[i,a]**2 for i,b in enumerate(lat.bonds))*DP*np.exp(-Phi)*R*win
            Gc=-np.expm1(-beta*Wp)*ft(Cc)/(2*Wp*chi[a])+deph
            Gc=np.maximum(np.interp(np.abs(Om),Wp,Gc),1e-10)
            ReS=np.imag(hilbert(Gc)); sc=chi[a]*Gc/((Om-ReS)**2+Gc**2)
            Si=ft(Sinc); Sp=ft(SPa)
            si=np.maximum(-np.expm1(-beta*Wp)*(Si+Sp)/(2*Wp),0); sp=np.maximum(-np.expm1(-beta*Wp)*Sp/(2*Wp),0)
            new=sc[pos]+si; dl=max(dl,np.max(np.abs(new-resig[a]))/np.max(new))
            resig[a]=mix*new+(1-mix)*resig[a]
            i0=np.argmin(np.abs(Om))
            out[a]=dict(mu=chi[a]/Gc[i0]+si[0],mu_coh=chi[a]/Gc[i0],mu_inc=si[0],mu_P=sp[0],sc=sc[pos],si=si)
        if verbose: print(k,{a:round(out[a]['mu'],4) for a in dirs},'chg',round(dl,5),flush=True)
        if dl<1e-4: break
    return dict(dirs=out,f=f,g=g,chi=chi,Om=Wp,iters=k+1,deph=deph)

def solve_qp(lat,EH,T,wP,tmax=600.0,dt=0.05,it=60,mix=0.4,Nk=48,dirs=(0,1,2),verbose=False,dnu=0.002,modesP=None):
    """Coherent channel with a k-resolved quasiparticle (self-consistent lifetime) closure; incoherent channels as in solve()."""
    g=np.sqrt(EH); beta=1/T; nB=1/np.expm1(beta); nP=1/np.expm1(beta*wP)
    if modesP is None: modesP=[(wP,1.0)]
    MP_=[(w_,lam,1/np.expm1(beta*w_)) for w_,lam in modesP]   # (frequency, weight of g^2, occupation)
    kap=lat.kgrid(Nk); f=f_opt(lat,g,beta,kap); red=np.exp(-f*f*(2*nB+1)); Jt=[b[2]*red for b in lat.bonds]
    e,v,m=band(lat,kap,Jt); w=np.exp(-beta*(e-e.min())); w/=w.sum()
    chi=np.array([np.sum(w*m[:,a]) for a in range(3)]); dirs=[a for a in dirs if chi[a]>1e-12]
    gPt2=[b[3]**2*np.exp(-2*f*f*(2*nB+1)) for b in lat.bonds]
    span=4*sum(abs(x) for x in Jt)+1; nu=np.arange(-span,span,dnu); nb=len(nu)
    HH=np.zeros((len(dirs),nb)); HP=np.zeros((len(dirs),nb)); H0H=np.zeros(nb); H0P=np.zeros(nb)
    for q in kap:
        eq,vq,_=band(lat,kap+q[None],Jt); dE=eq-e; idx=np.clip(((dE+span)/dnu).astype(int),0,nb-1)
        MP=sum(4*gp*np.cos(lat.phase(kap,b[1])+0.5*lat.phase(q[None],b[1]))**2 for b,gp in zip(lat.bonds,gPt2) if b[3]>0) if any(b[3]>0 for b in lat.bonds) else 0*e
        H0H+=np.bincount(idx,w,nb); H0P+=np.bincount(idx,w*MP,nb)
        for ia,a in enumerate(dirs):
            dv2=(v[:,a]-vq[:,a])**2; HH[ia]+=np.bincount(idx,w*dv2,nb); HP[ia]+=np.bincount(idx,w*MP*dv2,nb)
    HH/=len(kap)*dnu; HP/=len(kap)*dnu; H0H/=len(kap)*dnu; H0P/=len(kap)*dnu        # densities in transition energy
    gr2=(g-f)**2
    def lor_conv(h,gam):
        hw=min(int(40*gam/dnu)+2,len(h)-1); x=np.arange(-hw,hw+1)*dnu; L=gam/np.pi/(x**2+gam**2); L/=L.sum()*dnu
        full=np.convolve(h,L,'full')*dnu; return full[hw:hw+len(h)]
    def at(hc,x): return np.interp(x,nu,hc)
    def Ct(hc_H,hc_P,Om_):    # C~(Omega)=2pi sum over phonons [(n+1) S(Omega-w) + n S(Omega+w)]
        return 2*np.pi*(gr2*((nB+1)*at(hc_H,Om_-1)+nB*at(hc_H,Om_+1))+sum(lam*((n_+1)*at(hc_P,Om_-w_)+n_*at(hc_P,Om_+w_)) for w_,lam,n_ in MP_))
    # incoherent machinery from solve(): walk closure for R(t)
    qk=kap if len(kap)<=4096 else lat.kgrid(max(8,int(round(len(kap)**(1/lat.d)/2))))
    cq=np.array([1-np.cos(lat.phase(qk,b[1])) for b in lat.bonds]); fam_of=[b[4] for b in lat.bonds]; vec=np.array(lat.vec)
    t=np.arange(0,tmax,dt); DP=sum(lam*((n_+1)*np.exp(-1j*w_*t)+n_*np.exp(1j*w_*t)) for w_,lam,n_ in MP_)
    Phi=2*f*f*((2*nB+1)*(1-np.cos(t))+1j*np.sin(t)); Pinf=2*f*f*(2*nB+1); win=np.exp(-(t/tmax*6)**2)
    Nf=2**17; wf=2*np.pi*np.fft.fftfreq(Nf,dt); o=np.argsort(wf)
    def ft(C):
        Cp=np.zeros(Nf,complex); Cp[:len(C)]=C; Cp[0]*=0.5
        F=np.fft.ifft(Cp)*Nf*dt; return np.interp(Wp,wf[o],2*np.real(F[o]))
    resig={a:chi[a]*0.5/(Wp**2+0.25) for a in dirs}; gam=0.01
    for k in range(it):
        Wd={a:Wit(t,resig[a],beta) for a in dirs}
        for a in (0,1,2): Wd.setdefault(a,np.zeros_like(t,dtype=complex))
        wf_={'d':0*t,'i':0*t}
        for fam,ax in (('d',1),('i',2)):
            if fam in lat.fams: wf_[fam]=Wd[ax]/sum(vec[i,ax]**2 for i in range(len(vec)) if fam_of[i]==fam)
        rest=Wd[0]-sum(vec[i,0]**2*wf_[fam_of[i]] for i in range(len(vec)) if fam_of[i] in ('d','i'))
        wf_['b']=rest/sum(vec[i,0]**2 for i in range(len(vec)) if fam_of[i]=='b')
        R=np.zeros(len(t),complex)
        for s0 in range(0,len(t),1500):
            sl=slice(s0,min(s0+1500,len(t))); X=np.zeros((sl.stop-sl.start,len(qk)),complex)
            for i in range(len(lat.bonds)): X+=np.outer(wf_[fam_of[i]][sl],cq[i])
            R[sl]=np.exp(-X).mean(1)
        X0=ft(R*(np.exp(-Phi)-np.exp(-Pinf))*win)[0]; XP0=ft(R*DP*np.exp(-Phi)*win)[0]
        deph=max(sum(b[2]**2*X0+b[3]**2*XP0 for b in lat.bonds),0)
        # quasiparticle out-scattering rate (thermal average) at current width -> new width
        h0H=lor_conv(H0H,gam); h0P=lor_conv(H0P,gam)
        Gout=2*np.pi*(gr2*((nB+1)*at(h0H,-1.0)+nB*at(h0H,1.0))+sum(lam*((n_+1)*at(h0P,-w_)+n_*at(h0P,w_)) for w_,lam,n_ in MP_))
        gam_new=max(Gout+deph,1e-4); dg=abs(gam_new-gam)/gam_new; gam=0.5*gam+0.5*gam_new
        dl=0; out={}
        for ia,a in enumerate(dirs):
            hH=lor_conv(HH[ia],gam); hP=lor_conv(HP[ia],gam)
            Gc=-np.expm1(-beta*Wp)*Ct(hH,hP,Wp)/(2*Wp*chi[a])+deph
            G0=beta*Ct(hH,hP,np.array([0.0]))[0]/(2*chi[a])+deph
            Gc=np.maximum(np.interp(np.abs(Om),Wp,Gc),1e-10); Gc[np.argmin(np.abs(Om))]=G0
            ReS=np.imag(hilbert(Gc)); sc=chi[a]*Gc/((Om-ReS)**2+Gc**2)
            Sinc=2*sum(b[2]**2*vec[i,a]**2 for i,b in enumerate(lat.bonds))*R*(np.exp(-Phi)-np.exp(-Pinf))*win
            SPa=2*sum(b[3]**2*vec[i,a]**2 for i,b in enumerate(lat.bonds))*DP*np.exp(-Phi)*R*win
            Si=ft(Sinc); Sp=ft(SPa)
            si=np.maximum(-np.expm1(-beta*Wp)*(Si+Sp)/(2*Wp),0); sp=np.maximum(-np.expm1(-beta*Wp)*Sp/(2*Wp),0)
            new=sc[pos]+si; dl=max(dl,np.max(np.abs(new-resig[a]))/np.max(new))
            resig[a]=mix*new+(1-mix)*resig[a]
            out[a]=dict(mu=chi[a]/G0+si[0],mu_coh=chi[a]/G0,mu_inc=si[0],mu_P=sp[0],sc=sc[pos],si=si)
        if verbose: print(k,{a:round(out[a]['mu'],4) for a in dirs},'gam',round(gam,5),'chg',round(dl,5),flush=True)
        if dl<1e-4 and dg<1e-3: break
    return dict(dirs=out,f=f,g=g,chi=chi,Om=Wp,iters=k+1,deph=deph,gam=gam)
