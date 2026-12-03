import numpy as np, sys, time
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
def configs(L,M):
    out=[]
    def rec(i,left,cur):
        if i==L: out.append(tuple(cur)); return
        for k in range(left+1):
            cur.append(k); rec(i+1,left-k,cur); cur.pop()
    rec(0,M,[]); return out
def edP(N,M,gH,gP,J,K=0.0,wP=1.0):
    # basis: (site phonons s_0..s_{N-1}, bond phonons p_0..p_{N-1}); electron at site 0; bond b joins b,b+1
    C=configs(2*N,M); idx={c:i for i,c in enumerate(C)}; rows=[];cols=[];vals=[]
    def add(c2,i,v):
        rows.append(idx[c2]); cols.append(i); vals.append(v)
    for i,c in enumerate(C):
        s=list(c[:N]); p=list(c[N:]); tot=sum(c)
        rows.append(i);cols.append(i);vals.append(float(sum(s))+wP*float(sum(p)))
        if tot<M: add(tuple([s[0]+1]+s[1:]+p),i,gH*np.sqrt(s[0]+1))
        if s[0]>0: add(tuple([s[0]-1]+s[1:]+p),i,gH*np.sqrt(s[0]))
        for d,bond,ph in [(1,0,np.exp(1j*K)),(-1,N-1,np.exp(-1j*K))]:
            # hop by d across bond 'bond' with amplitude -(J - gP u_bond); then translate so electron at 0
            opts=[(list(p),-J)]
            if tot<M: pp=list(p); pp[bond]+=1; opts.append((pp,gP*np.sqrt(pp[bond])))
            if p[bond]>0: pp=list(p); pp[bond]-=1; opts.append((pp,gP*np.sqrt(p[bond])))
            for pp,amp in opts:
                s2=tuple(s[(j+d)%N] for j in range(N)); p2=tuple(pp[(j+d)%N] for j in range(N))
                add(s2+p2,i,amp*ph)
    D=len(C); H=coo_matrix((np.array(vals),(rows,cols)),shape=(D,D)).tocsr()
    if K==0: H=H.real
    return float(np.real(eigsh(H,k=1,which='SA',tol=1e-9)[0][0])),D
if __name__=='__main__':
    for N,M in [(4,10),(6,8),(6,9)]:
        t0=time.time(); E,D=edP(N,M,np.sqrt(1.0),0.4,1.0); print(N,M,D,round(E+2,5),round(time.time()-t0,1),flush=True)
