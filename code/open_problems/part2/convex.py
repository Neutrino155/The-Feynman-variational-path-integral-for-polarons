import numpy as np, itertools
rng=np.random.default_rng(1)
def lattice(L,kind,pbc):
    if kind=='1d':
        N=L; K=np.zeros((N,N))
        for i in range(N-1): K[i,i+1]=K[i+1,i]=-1
        if pbc: K[0,N-1]=K[N-1,0]=-1
    else:
        N=L*L; K=np.zeros((N,N))
        for x in range(L):
            for y in range(L):
                i=x*L+y
                for dx,dy in [(1,0),(0,1)]:
                    if (x+dx<L and y+dy<L) or pbc:
                        j=((x+dx)%L)*L+(y+dy)%L; K[i,j]=K[j,i]=-1
    return K
from scipy.linalg import expm
def logdet(K,x,dt,mu):
    N=K.shape[0]; eK=expm(-dt*(K-mu*np.eye(N))); B=np.eye(N)
    for t in range(x.shape[0]): B=np.diag(np.exp(dt*x[t]))@eK@B
    s,l=np.linalg.slogdet(np.eye(N)+B); return l, s
def logdet(K,x,dt,mu):
    N=K.shape[0]; eK=expm(-dt*(K-mu*np.eye(N)))
    Q=np.eye(N); d=np.ones(N); T=np.eye(N)
    for t in range(x.shape[0]):
        M=(np.diag(np.exp(dt*x[t]))@eK@Q)*d[None,:]
        Q,R=np.linalg.qr(M); dd=np.diag(R).copy(); sg=np.sign(dd); dd=np.abs(dd)
        Q=Q*sg[None,:]; R=(R*sg[:,None]) ; T=(R/dd[:,None])@T; d=dd
    Db=np.maximum(d,1); Ds=np.minimum(d,1)
    M=(Q.T@np.linalg.inv(T))/Db[:,None]+np.diag(Ds)
    s1,l1=np.linalg.slogdet(Q); s2,l2=np.linalg.slogdet(M); s3,l3=np.linalg.slogdet(T)
    return l1+l2+l3+np.log(Db).sum(), s1*s2*s3
