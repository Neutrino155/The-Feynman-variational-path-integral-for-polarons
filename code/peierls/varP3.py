import numpy as np
from scipy.optimize import minimize
Q=(2*np.pi*(np.arange(256)+0.5)/256-np.pi)
R=3; RS=list(range(-R+1,R+1))     # electron position relative to left site of the excited bond (bond joins 0 and 1)
NS=3+len(RS)
def ix(r): return 3+RS.index(r)
def gen(p,q):
    l0,lb,lf,nu,la,mu,ki,ko=p
    e=np.exp(1j*q); ei=np.conj(e); M=np.zeros((len(q),NS,NS),complex)
    M[:,0,1]=l0*e; M[:,0,2]=l0*ei; M[:,0,ix(1)]+=la*e; M[:,0,ix(0)]+=la*ei
    M[:,1,0]=lb*ei+nu; M[:,1,1]+=lf*e
    M[:,2,0]=lb*e+nu;  M[:,2,2]+=lf*ei
    for r in RS:
        i=ix(r)
        kp=ki if r<=0 else ko; km=ki if r>=1 else ko   # toward the bond (sites 0,1) vs away
        if r+1 in RS: M[:,i,ix(r+1)]+=kp*e
        if r-1 in RS: M[:,i,ix(r-1)]+=km*ei
        if r==0: M[:,i,0]+=mu*e      # absorb while crossing bond 0->1
        if r==1: M[:,i,0]+=mu*ei     # absorb while crossing 1->0
    out=np.zeros(NS)
    out[0]=2*(l0+la); out[1]=out[2]=lb+lf+nu
    for r in RS:
        kp=ki if r<=0 else ko; km=ki if r>=1 else ko
        out[ix(r)]=kp*(r+1 in RS)+km*(r-1 in RS)+mu*(r in (0,1))
    for i in range(NS): M[:,i,i]-=out[i]
    return M
def stat(M0):
    A=np.vstack([M0.T,np.ones(NS)]); b=np.zeros(NS+1); b[-1]=1; return np.linalg.lstsq(A,b,rcond=None)[0]
def c(l,J): return l*np.log(l/J)-l+J
def ca(l,g): return l*np.log(l/g)-l
def E(lp,aH,gP,J=1.0,w0=1.0,full=False):
    p=np.exp(np.clip(lp,-15,6)); l0,lb,lf,nu,la,mu,ki,ko=p; g2=2*aH*J*w0
    pi=stat(gen(p,np.zeros(1))[0].real)
    cost=pi[0]*(2*c(l0,J)+2*ca(la,gP))+(pi[1]+pi[2])*(c(lb,J)+c(lf,J))
    for r in RS:
        kp=ki if r<=0 else ko; km=ki if r>=1 else ko
        hc=(c(kp,J) if r+1 in RS else J)+(c(km,J) if r-1 in RS else J)
        cost+=pi[ix(r)]*(w0+hc+(ca(mu,gP) if r in (0,1) else 0))
    M=gen(p,Q); x=np.linalg.solve(np.eye(NS)[None]-M,np.ones((len(Q),NS,1),complex))[...,0]
    Ev=-2*J+cost-g2*np.real(x@pi).mean()
    return (Ev,pi,p) if full else Ev
def solve(aH,gP):
    best=None
    for s in [(1,1,1,1,0.1,0.5,1.5,0.5),(0.5,2,0.5,0.5,0.1,0.5,1.5,0.3),(0.2,5,0.1,0.1,0.05,0.5,1,0.2),(0.9,1.1,0.9,1,0.2,0.3,2,0.5),(0.05,8,0.03,0.01,0.1,0.5,1,0.1)]:
        r=minimize(lambda p:E(p,aH,gP),np.log(s),method='Nelder-Mead',options=dict(xatol=1e-8,fatol=1e-11,maxiter=8000,maxfev=8000))
        r=minimize(lambda p:E(p,aH,gP),r.x,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=8000,maxfev=8000))
        if best is None or r.fun<best.fun: best=r
    return E(best.x,aH,gP,full=True)
if __name__=='__main__':
    from edP import edP
    for aH in [0.0,0.5,1.5]:
        for gP in [0.4,0.8]:
            Ev,pi,p=solve(aH,gP); Eex,_=edP(6,8 if aH<1 else 10,np.sqrt(2*aH),gP,1.0)
            print(aH,gP,'ED',round(Eex+2,4),'bound',round(Ev+2,4),'err',round(Ev-Eex,4),' assisted frac',round(pi[3:].sum(),3),flush=True)
