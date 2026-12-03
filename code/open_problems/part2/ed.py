import numpy as np
from itertools import product
def exact_grand(beta,t,w0,g,mu,nph=60):
    # Holstein dimer, spin-1/2. Symmetric mode solved exactly; antisymmetric by ED.
    # H = -t sum_s (c1s^+ c2s + h.c.) + w0 sum_i (b_i^+ b_i + 1/2) + g sum_i n_i (b_i+b_i^+) - mu N
    # fermion basis: occupations (n1u,n2u,n1d,n2d)
    b=np.diag(np.sqrt(np.arange(1,nph)),1); X=b+b.T; Nph=b.T@b
    I=np.eye(nph)
    Zs=1/(2*np.sinh(beta*w0/2))
    logterms=[]
    Nmean_num=[]
    for N in range(5):
        # single-spin sectors: n_up, n_down
        # build electronic Hamiltonian in sector N with dn = n1-n2 diagonal
        states=[s for s in product([0,1],repeat=4) if sum(s)==N]
        idx={s:k for k,s in enumerate(states)}
        D=len(states)
        Hel=np.zeros((D,D)); dn=np.zeros(D)
        for s in states:
            k=idx[s]; dn[k]=s[0]+s[2]-s[1]-s[3]
            for (a,c) in [(0,1),(2,3)]:
                for (i,j) in [(a,c),(c,a)]:
                    if s[j]==1 and s[i]==0:
                        s2=list(s); s2[j]=0; s2[i]=1; s2=tuple(s2)
                        # sign: hop between adjacent orbitals in same spin, nothing between -> +1
                        Hel[idx[s2],k]+=-t
        H=np.kron(Hel,I)+np.kron(np.eye(D),w0*(Nph+0.5*I))+(g/np.sqrt(2))*np.kron(np.diag(dn),X)
        H+= (-mu*N - g**2*N**2/(2*w0))*np.eye(D*nph)
        e=np.linalg.eigvalsh(H)
        logterms.append(np.log(Zs)+np.log(np.sum(np.exp(-beta*(e-e.min()))))-beta*e.min())
    lt=np.array(logterms); lZ=np.logaddexp.reduce(lt)
    p=np.exp(lt-lZ)
    return -lZ/beta, p@np.arange(5)
if __name__=="__main__":
    print(exact_grand(4,1,1,0.0,0.0))
    # free check: g=0: Omega = 2*free phonons + 2*(-1/b) sum_k ln(1+e^{-b(e_k-mu)})
    b=4; print(2*np.log(2*np.sinh(b/2))/b - 2*(np.log(1+np.exp(b))+np.log(1+np.exp(-b)))/b)
