import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from lat_mu import solveF_T1, mu_T1
def gamma_fva(alpha,gamma,beta,Om,Nk=6000):
    J=1/gamma; g2=2*alpha/gamma; nB=1/np.expm1(beta)
    Jp,_=solveF_T1(alpha,gamma,beta,1)
    k=2*np.pi*(np.arange(Nk)+0.5)/Nk-np.pi
    nk=np.exp(2*beta*Jp*(np.cos(k)-1)); nk/=nk.mean()
    v=lambda kk: 2*J*np.sin(kk); chi0=np.mean(nk*2*J*np.cos(k))
    C=np.zeros(len(Om))
    for i,O in enumerate(Om):
        tot=0.0
        for shift,wt in [((1.0-O)/(2*Jp),nB+1),(-(1.0+O)/(2*Jp),nB)]:
            c=np.cos(k)+shift; ok=np.abs(c)<1
            if not ok.any(): continue
            kp=np.arccos(c[ok]); s=np.sqrt(1-c[ok]**2)
            for root in (kp,-kp):
                tot+=wt*np.sum(nk[ok]*(v(root)-v(k[ok]))**2/(2*Jp*np.maximum(s,1e-9)))/Nk
        C[i]=g2*tot
    return C,Jp,chi0
def gamma_from_C(C,Om,beta,chi0):
    return np.where(np.abs(Om)>1e-9,-np.expm1(-beta*Om)*C/(2*np.where(np.abs(Om)>1e-9,Om,1)*chi0),beta*C/(2*chi0))
if __name__=='__main__':
    Om=np.linspace(-20,20,801)
    for a,T in [(0.25,1.0),(1.0,1.0)]:
        C,Jp,chi0=gamma_fva(a,1.0,1/T,Om); G=gamma_from_C(C,Om,1/T,chi0); i0=np.argmin(abs(Om))
        mu,_=mu_T1(Jp,a,1.0,1/T)
        print(a,T,'mu from Gamma_FVA(0)',round(chi0/G[i0],4),' mu_T1 code',round(mu,4),' support',Om[G>1e-6*G.max()].min(),Om[G>1e-6*G.max()].max())
