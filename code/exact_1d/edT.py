import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from ed import configs
def sector(N,M,g,J,K,C,idx):
    D=len(C); H=np.zeros((D,D),complex); Sp=np.zeros((D,D))
    for i,c in enumerate(C):
        H[i,i]+=sum(c); n0=c[0]
        if sum(c)<M: H[idx[(n0+1,)+c[1:]],i]+=g*np.sqrt(n0+1)
        if n0>0: H[idx[(n0-1,)+c[1:]],i]+=g*np.sqrt(n0)
        cp=tuple(c[(j+1)%N] for j in range(N)); Sp[idx[cp],i]+=1.0      # electron hop +1 (phonons translated)
    Sm=Sp.T
    T=J*(np.exp(1j*K)*Sp+np.exp(-1j*K)*Sm)
    H+=-T
    jop=1j*J*(np.exp(1j*K)*Sp-np.exp(-1j*K)*Sm)
    return H,jop,T
def run(N,M,g,J,betas):
    C=configs(N,M); idx={c:i for i,c in enumerate(C)}
    data=[]
    for m in range(N//2+1):
        K=2*np.pi*m/N; H,jop,T=sector(N,M,g,J,K,C,idx)
        E,V=np.linalg.eigh(H); jm=V.conj().T@jop@V; kd=np.real(np.einsum('ij,ik,kj->j',V.conj(),T,V))
        mult=1 if (m==0 or 2*m==N) else 2
        for _ in range(mult): data.append((E,np.abs(jm)**2,kd))
    Eall=np.concatenate([d[0] for d in data]); E0=Eall.min()
    nph=np.array([sum(c) for c in C]); out={}
    for beta in betas:
        Z=sum(np.sum(np.exp(-beta*(d[0]-E0))) for d in data)
        kin=sum(np.sum(np.exp(-beta*(d[0]-E0))*d[2]) for d in data)/Z
        Zph=np.sum(np.exp(-beta*nph))                               # truncated free phonons (same cutoff)
        F=-(np.log(Z)-beta*E0-np.log(Zph))/beta                      # electron free energy per carrier (N sites in Z)
        F=F+np.log(N)/beta*0                                          # per-site normalisation handled below
        Fsite=-(np.log(Z/N)-beta*E0-np.log(Zph))/beta
        lines=[]
        for E,j2,_ in data:
            w=np.exp(-beta*(E-E0))/Z
            Om=E[None,:]-E[:,None]
            lines.append((Om.ravel(),(w[:,None]*j2).ravel()))
        Om=np.concatenate([l[0] for l in lines]); A=np.concatenate([l[1] for l in lines])
        # Re sigma(Om) = (pi/Om)(1-e^{-b Om}) sum w_n |j_nm|^2 delta(Om - E_m+E_n)  ; Om->0 limit: pi*beta*...
        wt=np.where(np.abs(Om)>1e-9,np.pi*(-np.expm1(-beta*Om))/np.where(np.abs(Om)>1e-9,Om,1),np.pi*beta)*A
        reg=np.abs(Om)>1e-8; wt=wt[reg]; Om=Om[reg]
        D=kin-np.sum(wt)/np.pi
        out[beta]=dict(F=Fsite,Om=Om,wt=wt,E0=E0,kin=kin,D=D)
    return out
def broadened(res,W,eta):
    Om,wt=res['Om'],res['wt']
    return np.array([np.sum(wt*eta/np.pi/((w-Om)**2+eta**2)) for w in W])
if __name__=='__main__':
    import time
    for (N,M) in [(4,12),(4,14),(6,8),(6,9)]:
        t0=time.time(); r=run(N,M,np.sqrt(2*1.0),1.0,[1.0])[1.0]
        fsum=np.sum(r['wt'])/np.pi*... if False else None
        chi=np.sum(r['wt'][r['Om']>1e-9])*2/np.pi/2 + 0
        print(N,M,'F',round(r['F'],4),'sum rule (2/pi) int_0^inf Re s',round(np.sum(r['wt'][r['Om']>0])*2/np.pi/np.pi*np.pi,4),'t',round(time.time()-t0,1),flush=True)
