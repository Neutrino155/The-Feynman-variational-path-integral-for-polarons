import numpy as np
from scipy.optimize import minimize
Q=(2*np.pi*(np.arange(256)+0.5)/256-np.pi)
R=3; RS=list(range(-R+1,R+1)); SS=[x for x in range(-R+1,R) if x!=0]+[0]   # s=0: second phonon on the same bond
NL=8
ST=['0','+','-']+[('E1',r) for r in RS]+[('E2',r,s) for r in RS for s in SS]+[('L',n,r) for n in range(3,NL+1) for r in RS]
IX={k:i for i,k in enumerate(ST)}; NS=len(ST)
def c(l,J): return l*np.log(l/J)-l+J
def ca(l,g): return l*np.log(l/g)-l
def build(p,J,gP,wP,K2=True):
    """returns list of transitions (i,j,rate,step) and per-state cost"""
    l0,lb,lf,nu,la,mu,ki,ko,la2,mu2,k2i,k2o=p[:12]
    rd=p[12:] if len(p)>12 else None   # distance-resolved E1 rates: b1 (bare crossing), o1, o2 (away), a2, a3 (toward)
    T=[]; cost=np.zeros(NS)
    T+=[(0,1,l0,1),(0,2,l0,-1),(0,IX[('E1',1)],la,1),(0,IX[('E1',0)],la,-1)]
    cost[0]=2*c(l0,J)+2*ca(la,gP)
    for i,d in [(1,1),(2,-1)]:
        T+=[(i,0,lb,-d),(i,i,lf,d),(i,0,nu,0)]; cost[i]=c(lb,J)+c(lf,J)
    for r in RS:
        i=IX[('E1',r)]; cst=wP
        for d in (1,-1):
            rn=r+d; toward=(r<=0 and d==1) or (r>=1 and d==-1); k=ki if toward else ko
            if rd is not None:
                m=r if r>=1 else 1-r
                if toward: k=rd[0] if m==1 else rd[3 if m==2 else 4]
                else: k=rd[1] if m==1 else rd[2]
            if rn in RS: T.append((i,IX[('E1',rn)],k,d)); cst+=c(k,J)
            else: cst+=J
            crossed=r if d==1 else r-1           # left site of the bond crossed
            if crossed==0:                       # close bond 1, or excite it a second time
                T.append((i,0,mu,d)); cst+=ca(mu,gP)
                if K2 and rn in RS: T.append((i,IX[('E2',rn,0)],la2,d)); cst+=ca(la2,gP)
            elif K2 and rn in RS and crossed in SS:
                T.append((i,IX[('E2',rn,crossed)],la2,d)); cst+=ca(la2,gP)
        cost[i]=cst
    for r in RS:
        for s in SS:
            i=IX[('E2',r,s)]; cst=2*wP
            for d in (1,-1):
                rn=r+d; toward=(r<=s and d==1) or (r>=s+1 and d==-1); k=k2i if toward else k2o
                if rn in RS: T.append((i,IX[('E2',rn,s)],k,d)); cst+=c(k,J)
                else: cst+=J
                crossed=r if d==1 else r-1
                if s==0 and crossed==0 and rn in RS:   # doubly excited bond: close either pairing (weight 2 g_P), or add a third
                    T.append((i,IX[('E1',rn)],mu2,d)); cst+=ca(mu2,2*gP)
                    if NL>=3: T.append((i,IX[('L',3,rn)],la2,d)); cst+=ca(la2,gP)
                elif crossed==s and rn in RS:      # close bond 2 -> single excursion around bond 1
                    T.append((i,IX[('E1',rn)],mu2,d)); cst+=ca(mu2,gP)
                elif crossed==0 and (rn-s) in RS:  # close bond 1 -> single excursion around bond 2
                    T.append((i,IX[('E1',rn-s)],mu2,d)); cst+=ca(mu2,gP)
            cost[i]=cst
    for n in range(3,NL+1):                     # ladder: n phonons on the same bond
        for r in RS:
            i=IX[('L',n,r)]; cst=n*wP
            for d in (1,-1):
                rn=r+d; toward=(r<=0 and d==1) or (r>=1 and d==-1); k=k2i if toward else k2o
                if rn in RS: T.append((i,IX[('L',n,rn)],k,d)); cst+=c(k,J)
                else: cst+=J
                crossed=r if d==1 else r-1
                if crossed==0 and rn in RS:
                    dn=IX[('E2',rn,0)] if n==3 else IX[('L',n-1,rn)]
                    T.append((i,dn,mu2*n/2,d)); cst+=ca(mu2*n/2,n*gP)
                    if n<NL: T.append((i,IX[('L',n+1,rn)],la2,d)); cst+=ca(la2,gP)
            cost[i]=cst
    return T,cost
def gen(T,q):
    M=np.zeros((len(q),NS,NS),complex)
    for i,j,r,d in T:
        M[:,i,j]+=r*np.exp(1j*d*q); M[:,i,i]-=r
    return M
def stat(M0):
    A=np.vstack([M0.T,np.ones(NS)]); b=np.zeros(NS+1); b[-1]=1; return np.linalg.lstsq(A,b,rcond=None)[0]
def E(lp,aH,gP,wP=1.0,J=1.0,K2=True,full=False):
    p=np.exp(np.clip(lp,-14,6)); T,cost=build(p,J,gP,wP,K2)
    pi=stat(gen(T,np.zeros(1))[0].real)
    M=gen(T,Q); x=np.linalg.solve(np.eye(NS)[None]-M,np.ones((len(Q),NS,1),complex))[...,0]   # Holstein omega_H=1
    Ev=-2*J+pi@cost-2*aH*J*np.real(x@pi).mean()
    if full:
        n2=sum(pi[IX[k]] for k in ST if isinstance(k,tuple) and k[0]=='E2'); n1=sum(pi[IX[k]] for k in ST if isinstance(k,tuple) and k[0]=='E1')
        return Ev,n1,n2
    return Ev
def solve(aH,gP,wP=1.0,K2=True):
    best=None
    for s in [(1,1,1,1,0.1,0.5,1.5,0.5,0.1,0.5,1.5,0.5),(0.5,2,0.5,0.5,0.3,0.8,1.5,0.3,0.3,0.8,1.5,0.3),(0.2,5,0.1,0.1,0.3,0.6,1,0.2,0.3,0.6,1,0.2)]:
        if not K2: s=s[:8]+(1e-6,1,1,1)
        r=minimize(lambda x:E(x,aH,gP,wP,K2=K2),np.log(s),method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-10,maxiter=8000,maxfev=8000))
        r=minimize(lambda x:E(x,aH,gP,wP,K2=K2),r.x,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-11,maxiter=6000,maxfev=6000))
        if best is None or r.fun<best.fun: best=r
    return E(best.x,aH,gP,wP,K2=K2,full=True)+(best.x,)
if __name__=='__main__':
    import time
    t=time.time(); e1=solve(0.0,0.8,K2=False); print('one-bond',round(e1[0]+2,4),round(time.time()-t),'s (varP3 gave -0.5278)',flush=True)
    t=time.time(); e2=solve(0.0,0.8); print('two-bond',round(e2[0]+2,4),'occupations E1,E2',round(e2[1],3),round(e2[2],3),round(time.time()-t),'s; ED -0.7623',flush=True)
