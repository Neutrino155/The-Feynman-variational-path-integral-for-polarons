import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from lat_mu import solveF_T1
def scba(alpha,beta,Jp,J=1.0,Nk=1200,it=60):
    g2=2*alpha; nB=1/np.expm1(beta)
    k=2*np.pi*(np.arange(Nk)+0.5)/Nk-np.pi; ek=-2*Jp*np.cos(k)
    gam=np.full(Nk,0.05)
    for _ in range(it):
        # decay rate gamma(eps) = pi g2 [(n+1) A_loc(eps-w0) + n A_loc(eps+w0)], A_loc broadened Lorentzian
        def Aloc(e):
            return np.mean(gam[None,:]/np.pi/((e[:,None]-ek[None,:])**2+gam[None,:]**2),axis=1)
        new=np.pi*g2*((nB+1)*Aloc(ek-1.0)+nB*Aloc(ek+1.0))+1e-4
        if np.max(np.abs(new-gam))<1e-6: break
        gam=0.5*gam+0.5*new
    return k,ek,gam
def gamma_thornber(alpha,beta,Om,chi0,J=1.0,Nk=600):
    g2=2*alpha; nB=1/np.expm1(beta)
    Jp,_=solveF_T1(alpha,1.0,beta,1)
    k,ek,gam=scba(alpha,beta,Jp,J,Nk=Nk)
    nk=np.exp(-beta*(ek-ek.min())); nk/=nk.mean()
    v=2*J*np.sin(k); V2=(v[None,:]-v[:,None])**2; GS=gam[:,None]+gam[None,:]
    C=np.zeros(len(Om))
    for i,O in enumerate(Om):
        tot=0.0
        for s,w in [(+1,nB+1),(-1,nB)]:
            x=O+ek[:,None]-ek[None,:]-s*1.0
            L=2*GS/(x**2+GS**2)        # 2 pi delta -> Lorentzian
            tot+=w*np.mean(nk[:,None]*V2*L)
        C[i]=g2*tot
    G=np.where(np.abs(Om)>1e-9,-np.expm1(-beta*Om)*C/(2*np.where(np.abs(Om)>1e-9,Om,1)*chi0),beta*C/(2*chi0))
    return G,Jp,gam
if __name__=='__main__':
    from gfva import gamma_fva, gamma_from_C
    Om=np.linspace(-12,12,481)
    for a,T in [(0.25,1.0),(1.0,1.0),(2.0,1.0)]:
        chi0=1.0
        G,Jp,gam=gamma_thornber(a,1/T,Om,chi0); C,_,_=gamma_fva(a,1.0,1/T,Om,Nk=3000); G0=gamma_from_C(C,Om,1/T,chi0)
        i0=np.argmin(abs(Om)); print(a,T,"J'",round(Jp,4),'mean decay rate',round(gam.mean(),4),' Gamma(0): FVA',round(G0[i0],4),' self-consistent',round(G[i0],4))
