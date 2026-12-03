import numpy as np, time
import rub3d as M
from lat3d import Lattice, solve, band
kT=300*M.kB; beta=1/kT; wP=M.wP; nP=1/np.expm1(beta*wP)
L=Lattice([[.5,.5,0],[.5,-.5,0]],[('b',[1,1],M.Jb,M.gb,'b'),('b2',[2,2],M.Jb2,0.0,'b'),('AC1',[1,0],M.Jd,M.gd,'d'),('AC2',[0,1],M.Jd,M.gd,'d')])
def golden(Nk=96,eta=0.004):
    kap=L.kgrid(Nk); e,v,m=band(L,kap,[b[2] for b in L.bonds]); w=np.exp(-beta*(e-e.min())); w/=w.sum()
    chi=[np.sum(w*m[:,a]) for a in (0,1)]; C=[0.0,0.0]
    Lz=lambda x: eta/np.pi/(x**2+eta**2)
    for iq,q in enumerate(kap):
        eq,vq,_=band(L,kap+q[None],[b[2] for b in L.bonds]); dE=eq-e
        M2=sum(4*b[3]**2*np.cos(L.phase(kap,b[1])+0.5*L.phase(q[None],b[1]))**2 for b in L.bonds if b[3]>0)
        dele=(nP+1)*Lz(wP+dE)+nP*Lz(dE-wP)
        for a in (0,1): C[a]+=2*np.pi*np.sum(w*M2*(v[:,a]-vq[:,a])**2*dele)
    C=[c/len(kap) for c in C]
    return [chi[a]/(beta*C[a]/(2*chi[a])) for a in (0,1)],chi
if __name__=="__main__":
    t0=time.time(); mu,chi=golden()
    print('golden rule (Peierls only, 2D): mu_b',round(mu[0]*M.units[0],2),' mu_c',round(mu[1]*M.units[1],2),flush=True)
    r=solve(L,1e-12,kT,wP,Nk=48,Nq=32,dirs=(0,1))
    print('closure: mu_b',round(r['dirs'][0]['mu']*M.units[0],2),' mu_c',round(r['dirs'][1]['mu']*M.units[1],2),flush=True)
