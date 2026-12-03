import numpy as np
from numba import njit
from pimc import action, insert_sorted, delete_idx
from math import comb, factorial
from scipy.special import iv
@njit(cache=True)
def histG(J,beta,nsweep,seed):
    np.random.seed(seed); Nmax=400; g2=1e-12
    t=np.zeros(Nmax); d=np.zeros(Nmax,np.int64); N=0; S=action(t,d,N,beta,g2)
    tn=np.zeros(Nmax); dn=np.zeros(Nmax,np.int64); h=np.zeros(60)
    for sweep in range(nsweep):
        for mv in range(20):
            if np.random.random()<0.5:
                t1=np.random.random()*beta; t2=np.random.random()*beta
                dd=1 if np.random.random()<0.5 else -1
                for i in range(N): tn[i]=t[i]; dn[i]=d[i]
                Nn=insert_sorted(tn,dn,N,t1,dd); Nn=insert_sorted(tn,dn,Nn,t2,-dd)
                R=J*J*beta*beta*2.0/(Nn*(Nn-1))
                if np.random.random()<R:
                    for i in range(Nn): t[i]=tn[i]; d[i]=dn[i]
                    N=Nn
            else:
                if N<2: continue
                i=np.random.randint(N); j=(i+1+np.random.randint(N-1))%N
                if d[i]+d[j]!=0: continue
                for k in range(N): tn[k]=t[k]; dn[k]=d[k]
                a_,b_=(i,j) if i>j else (j,i)
                Nn=delete_idx(tn,dn,N,a_); Nn=delete_idx(tn,dn,Nn,b_)
                R=J*J*beta*beta*2.0/(N*(N-1))
                if np.random.random()<1.0/R:
                    for k in range(Nn): t[k]=tn[k]; d[k]=dn[k]
                    N=Nn
        h[min(N,59)]+=1
    return h
beta=1.0
h=histG(1.0,beta,200000,5); h/=h.sum()
ex=np.array([ (beta**n/factorial(n)*comb(n,n//2) if n%2==0 else 0) for n in range(12)]); ex/=iv(0,2*beta)
print(np.round(h[:10],4)); print(np.round(ex[:10],4))
