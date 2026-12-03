import numpy as np
from dressedP import solve
def golden(gP,T,J=1.0,w0=1.0,Nk=1200,eta=0.02):
    b=1/T; nB=1/np.expm1(b*w0); k=2*np.pi*np.arange(Nk)/Nk; K,Qq=np.meshgrid(k,k,indexing='ij')
    ek=lambda x:-2*J*np.cos(x); wts=np.exp(-b*ek(k)); wts/=wts.sum(); chi0=np.sum(wts*2*J*np.cos(k))
    M2=gP**2*4*np.cos(K+Qq/2)**2; dv2=(2*J*(np.sin(K)-np.sin(K+Qq)))**2; dE=ek(K+Qq)-ek(K)
    L=lambda x: eta/np.pi/(x**2+eta**2)
    Ct0=2*np.pi*np.sum(wts[:,None]*M2*dv2*((nB+1)*L(w0+dE)+nB*L(dE-w0)))/Nk   # C~(Omega=0)
    G=b*Ct0/(2*chi0); return chi0/G
if __name__=="__main__":
  for gP in [0.1,0.2]:
    for T in [0.5,1.0,2.0]:
        r=solve(0.0,T,gP=gP)
        print('gP',gP,'kT',T,'golden-rule mu',round(golden(gP,T),3),' closure mu',round(r['mu'],3),flush=True)
