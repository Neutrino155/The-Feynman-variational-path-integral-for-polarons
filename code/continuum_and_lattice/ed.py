import numpy as np, itertools, sys, time
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
def configs(N,M):
    out=[]
    def rec(i,left,cur):
        if i==N: out.append(tuple(cur)); return
        for k in range(left+1):
            cur.append(k); rec(i+1,left-k,cur); cur.pop()
    rec(0,M,[]); return out
def ed(N,M,g,J,w0=1.0,k=0.0):
    C=configs(N,M); idx={c:i for i,c in enumerate(C)}; D=len(C)
    rows=[];cols=[];vals=[]
    for i,c in enumerate(C):
        rows.append(i);cols.append(i);vals.append(w0*sum(c))
        n0=c[0]
        if sum(c)<M:   # b0^dagger
            c2=(n0+1,)+c[1:]; rows.append(idx[c2]);cols.append(i);vals.append(g*np.sqrt(n0+1))
        if n0>0:
            c2=(n0-1,)+c[1:]; rows.append(idx[c2]);cols.append(i);vals.append(g*np.sqrt(n0))
        # hop electron to +1: translate phonons so electron at 0: new config c'[j]=c[j+1]
        for s,ph in [(1,np.exp(1j*k)),(-1,np.exp(-1j*k))]:
            c2=tuple(c[(j+s)%N] for j in range(N))
            rows.append(idx[c2]);cols.append(i);vals.append(-J*ph)
    H=coo_matrix((np.array(vals),(rows,cols)),shape=(D,D)).tocsr()
    if k==0: H=H.real
    e=eigsh(H,k=1,which='SA',tol=1e-10)[0][0]
    return float(np.real(e)),D
if __name__=='__main__':
    gam=1.0; J=1/gam
    for a in [0.5,1.5]:
        g=np.sqrt(2*a/gam)
        for N,M in [(4,10),(6,10),(6,14),(8,10)]:
            t=time.time(); E,D=ed(N,M,g,J); print(a,N,M,D,round(E+2*J,6),round(time.time()-t,1),flush=True)
