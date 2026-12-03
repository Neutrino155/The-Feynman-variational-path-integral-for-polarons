import numpy as np
from numba import njit
from pimc import action, insert_sorted, delete_idx
from math import comb, factorial
from scipy.special import iv
@njit(cache=True)
def histN(J,g2,beta,nsweep,seed):
    np.random.seed(seed); Nmax=400
    t=np.zeros(Nmax); d=np.zeros(Nmax,np.int64); N=0; S=action(t,d,N,beta,g2)
    tn=np.zeros(Nmax); dn=np.zeros(Nmax,np.int64); h=np.zeros(60)
    for sweep in range(nsweep):
        for mv in range(20):
            if np.random.random()<0.5:
                if N==0:
                    t1=np.random.random()*beta; l=np.random.random()*beta; t2=t1+l
                    if t2>=beta: t2-=beta
                    dens=beta*beta; nseg=1
                else:
                    k=np.random.randint(N); Aa=t[k]; Bb=t[(k+1)%N]+(beta if k==N-1 else 0.0); L=Bb-Aa
                    u1=Aa+np.random.random()*L; u2=Aa+np.random.random()*L
                    if u2<u1: u1,u2=u2,u1
                    t1=u1-beta if u1>=beta else u1; t2=u2-beta if u2>=beta else u2
                    dens=L*L; nseg=N
                dd=1 if np.random.random()<0.5 else -1
                for i in range(N): tn[i]=t[i]; dn[i]=d[i]
                Nn=insert_sorted(tn,dn,N,t1,dd); Nn=insert_sorted(tn,dn,Nn,t2,-dd)
                Sn=action(tn,dn,Nn,beta,g2)
                R=J*J*np.exp(Sn-S)*nseg*dens/Nn if N>0 else J*J*np.exp(Sn-S)*dens
                if np.random.random()<R:
                    for i in range(Nn): t[i]=tn[i]; d[i]=dn[i]
                    N=Nn; S=Sn
            else:
                if N<2: continue
                i=np.random.randint(N); j=(i+1)%N
                if d[i]+d[j]!=0: continue
                for k in range(N): tn[k]=t[k]; dn[k]=d[k]
                if j>i:
                    Nn=delete_idx(tn,dn,N,j); Nn=delete_idx(tn,dn,Nn,i)
                else:
                    Nn=delete_idx(tn,dn,N,i); Nn=delete_idx(tn,dn,Nn,j)
                Sn=action(tn,dn,Nn,beta,g2)
                if Nn==0: R=J*J*np.exp(S-Sn)*beta*beta
                else:
                    ip=(i-1)%N; jn=(j+1)%N; L=t[jn]-t[ip]
                    if L<=0: L+=beta
                    R=J*J*np.exp(S-Sn)*Nn*L*L/N
                if np.random.random()<1.0/R:
                    for k in range(Nn): t[k]=tn[k]; d[k]=dn[k]
                    N=Nn; S=Sn
        h[min(N,59)]+=1
    return h
beta=1.0
h=histN(1.0,1e-12,beta,200000,5); h/=h.sum()
ex=np.array([ (beta**n/factorial(n)*comb(n,n//2) if n%2==0 else 0) for n in range(12)]); ex/=iv(0,2*beta)
print(np.round(h[:10],4)); print(np.round(ex[:10],4))
