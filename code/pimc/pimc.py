import numpy as np
from numba import njit
@njit(cache=True)
def Phi(u,beta,sh,ch):
    a=abs(u); return (np.cosh(beta/2-a)-ch)/sh+a
@njit(cache=True)
def action(t,d,N,beta,g2):
    sh=np.sinh(beta/2); ch=np.cosh(beta/2)
    if N==0: return g2*beta
    # build segments: [t_i, t_{i+1}) for i<N-1 ; wrapped split into [t_{N-1},beta) and [0,t_0)
    A=np.empty(N+1); B=np.empty(N+1); X=np.empty(N+1,np.int64)
    x=0
    for i in range(N-1):
        x+=d[i]; A[i]=t[i]; B[i]=t[i+1]; X[i]=x
    A[N-1]=t[N-1]; B[N-1]=beta; X[N-1]=0
    A[N]=0.0; B[N]=t[0]; X[N]=0
    S=0.0
    for i in range(N+1):
        for j in range(N+1):
            if X[i]==X[j]:
                a,b,c,e=A[i],B[i],A[j],B[j]
                S+=Phi(b-c,beta,sh,ch)-Phi(b-e,beta,sh,ch)-Phi(a-c,beta,sh,ch)+Phi(a-e,beta,sh,ch)
    return 0.5*g2*S
@njit(cache=True)
def positions(t,d,N,grid):
    out=np.zeros(len(grid),np.int64)
    if N==0: return out
    k=0; x=0
    for m in range(len(grid)):
        while k<N and t[k]<=grid[m]:
            x+=d[k]; k+=1
        out[m]=x
    return out
@njit(cache=True)
def insert_sorted(t,d,N,tn,dn):
    # insert time tn with dir dn keeping order; returns new N
    i=N
    while i>0 and t[i-1]>tn:
        t[i]=t[i-1]; d[i]=d[i-1]; i-=1
    t[i]=tn; d[i]=dn
    return N+1
@njit(cache=True)
def delete_idx(t,d,N,i):
    for k in range(i,N-1):
        t[k]=t[k+1]; d[k]=d[k+1]
    return N-1
@njit(cache=True)
def run(J,g2,beta,nsweep,ntherm,G,seed,nmoves=50,Nmax=4000,lags=np.zeros(0,np.int64)):
    np.random.seed(seed)
    t=np.zeros(Nmax); d=np.zeros(Nmax,np.int64); N=0
    S=action(t,d,N,beta,g2)
    grid=np.arange(G)*beta/G
    W=np.zeros(G); W2=np.zeros(G); Nacc=0.0; Sacc=0.0; nmeas=0
    nblk=20; blkW=np.zeros((nblk,G if len(lags)==0 else len(lags))); blkN=np.zeros(nblk); blkcount=np.zeros(nblk)
    tn=np.zeros(Nmax); dn=np.zeros(Nmax,np.int64)
    for sweep in range(nsweep+ntherm):
        for mv in range(nmoves):
            r=np.random.random()
            if r<0.2:
                # global pair insert / remove (kinks anywhere)
                if np.random.random()<0.5:
                    if N+2>=Nmax: continue
                    t1=np.random.random()*beta; t2=np.random.random()*beta
                    dd=1 if np.random.random()<0.5 else -1
                    for i in range(N): tn[i]=t[i]; dn[i]=d[i]
                    Nn=insert_sorted(tn,dn,N,t1,dd); Nn=insert_sorted(tn,dn,Nn,t2,-dd)
                    Sn=action(tn,dn,Nn,beta,g2)
                    R=J*J*np.exp(Sn-S)*beta*beta*2.0/(Nn*(Nn-1))
                    if np.random.random()<R:
                        for i in range(Nn): t[i]=tn[i]; d[i]=dn[i]
                        N=Nn; S=Sn
                else:
                    if N<2: continue
                    i=np.random.randint(N); j=(i+1+np.random.randint(N-1))%N
                    if d[i]+d[j]!=0: continue
                    for k in range(N): tn[k]=t[k]; dn[k]=d[k]
                    a_,b_=(i,j) if i>j else (j,i)
                    Nn=delete_idx(tn,dn,N,a_); Nn=delete_idx(tn,dn,Nn,b_)
                    Sn=action(tn,dn,Nn,beta,g2)
                    R=J*J*np.exp(S-Sn)*beta*beta*2.0/(N*(N-1))
                    if np.random.random()<1.0/R:
                        for k in range(Nn): t[k]=tn[k]; d[k]=dn[k]
                        N=Nn; S=Sn
            elif r<0.6:
                # insertion / removal
                if np.random.random()<0.5:
                    # insert
                    if N+2>=Nmax: continue
                    if N==0:
                        t1=np.random.random()*beta; l=np.random.random()*beta; t2=t1+l
                        if t2>=beta: t2-=beta
                        dens_fac=beta*beta; nseg=1
                    else:
                        k=np.random.randint(N)
                        Aa=t[k]; Bb=t[(k+1)%N]+(beta if k==N-1 else 0.0)
                        L=Bb-Aa
                        u1=Aa+np.random.random()*L; u2=Aa+np.random.random()*L
                        if u2<u1: u1,u2=u2,u1
                        t1=u1-beta if u1>=beta else u1; t2=u2-beta if u2>=beta else u2
                        dens_fac=L*L; nseg=N
                    dd=1 if np.random.random()<0.5 else -1
                    for i in range(N): tn[i]=t[i]; dn[i]=d[i]
                    Nn=insert_sorted(tn,dn,N,t1,dd); Nn=insert_sorted(tn,dn,Nn,t2,-dd)
                    Sn=action(tn,dn,Nn,beta,g2)
                    R=J*J*np.exp(Sn-S)*nseg*dens_fac/Nn if N>0 else J*J*np.exp(Sn-S)*dens_fac
                    if np.random.random()<R:
                        for i in range(Nn): t[i]=tn[i]; d[i]=dn[i]
                        N=Nn; S=Sn
                else:
                    # remove consecutive pair (i,i+1) cyclic
                    if N<2: continue
                    i=np.random.randint(N); j=(i+1)%N
                    if d[i]+d[j]!=0: continue
                    for k in range(N): tn[k]=t[k]; dn[k]=d[k]
                    if j>i:
                        Nn=delete_idx(tn,dn,N,j); Nn=delete_idx(tn,dn,Nn,i)
                    else:
                        Nn=delete_idx(tn,dn,N,i); Nn=delete_idx(tn,dn,Nn,j)
                    Sn=action(tn,dn,Nn,beta,g2)
                    if Nn==0:
                        R=J*J*np.exp(S-Sn)*beta*beta
                    else:
                        # merged segment: from kink before i to kink after j
                        ip=(i-1)%N; jn=(j+1)%N
                        L=t[jn]-t[ip]
                        if L<=0: L+=beta
                        nseg=Nn
                        R=J*J*np.exp(S-Sn)*nseg*L*L/N
                    if np.random.random()<1.0/R:
                        for k in range(Nn): t[k]=tn[k]; d[k]=dn[k]
                        N=Nn; S=Sn
            else:
                # shift a kink
                if N<2: continue
                i=np.random.randint(N); ip=(i-1)%N; jn=(i+1)%N
                lo=t[ip]; hi=t[jn]
                if hi<=lo: hi+=beta
                tnew=lo+np.random.random()*(hi-lo)
                if tnew>=beta: tnew-=beta
                for k in range(N): tn[k]=t[k]; dn[k]=d[k]
                dd=dn[i]; Nn=delete_idx(tn,dn,N,i); Nn=insert_sorted(tn,dn,Nn,tnew,dd)
                Sn=action(tn,dn,Nn,beta,g2)
                if np.random.random()<np.exp(Sn-S):
                    for k in range(Nn): t[k]=tn[k]; d[k]=dn[k]
                    S=Sn
        if sweep>=ntherm:
            x=positions(t,d,N,grid)
            b=(sweep-ntherm)*nblk//nsweep
            if len(lags)==0:
                for m in range(G):
                    s=0.0
                    for jj in range(G):
                        dx=x[(jj+m)%G]-x[jj]; s+=dx*dx
                    blkW[b,m]+=s/G
            else:
                for mi in range(len(lags)):
                    m=lags[mi]; s=0.0
                    for jj in range(G):
                        dx=x[(jj+m)%G]-x[jj]; s+=dx*dx
                    blkW[b,mi]+=s/G
            blkN[b]+=N; blkcount[b]+=1
    for b in range(nblk):
        blkW[b]/=blkcount[b]; blkN[b]/=blkcount[b]
    return blkW, blkN
