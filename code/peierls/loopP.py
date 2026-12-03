import numpy as np
from scipy.optimize import minimize
import varP3 as V
Nq=32; q=2*np.pi*(np.arange(Nq)+0.5)/Nq-np.pi
RS=V.RS; ix=V.ix; NS=V.NS
EXC=[ix(r) for r in RS]
def gen(p,qv,eps=np.zeros(7)):
    # types: 0 l0, 1 lb, 2 lf, 3 la, 4 mu, 5 ki, 6 ko  (forgetting nu not counted, as in the Holstein loop bound)
    l0,lb,lf,nu,la,mu,ki,ko=p; s=np.exp(eps)
    e=np.exp(1j*qv); ei=np.conj(e); M=np.zeros((len(qv),NS,NS),complex)
    M[:,0,1]=l0*s[0]*e; M[:,0,2]=l0*s[0]*ei; M[:,0,ix(1)]+=la*s[3]*e; M[:,0,ix(0)]+=la*s[3]*ei
    M[:,1,0]=lb*s[1]*ei+nu; M[:,1,1]+=lf*s[2]*e
    M[:,2,0]=lb*s[1]*e+nu;  M[:,2,2]+=lf*s[2]*ei
    out=np.zeros(NS); out[0]=2*(l0+la); out[1]=out[2]=lb+lf+nu
    for r in RS:
        i=ix(r); kp,tp=(ki,5) if r<=0 else (ko,6); km,tm=(ki,5) if r>=1 else (ko,6)
        if r+1 in RS: M[:,i,ix(r+1)]+=kp*s[tp]*e; out[i]+=kp
        if r-1 in RS: M[:,i,ix(r-1)]+=km*s[tm]*ei; out[i]+=km
        if r==0: M[:,i,0]+=mu*s[4]*e; out[i]+=mu
        if r==1: M[:,i,0]+=mu*s[4]*ei; out[i]+=mu
    for i in range(NS): M[:,i,i]-=out[i]
    return M,out
def statd(p):
    M0=gen(p,np.zeros(1))[0][0].real; A=np.vstack([M0.T,np.ones(NS)]); b=np.zeros(NS+1); b[-1]=1
    return np.linalg.lstsq(A,b,rcond=None)[0]
def expM(M,t):
    w,Vv=np.linalg.eig(M); return np.einsum('qij,qj,qjk->qik',Vv,np.exp(t*w),np.linalg.inv(Vv))
def lnZ(p,beta,pi,eps=np.zeros(7),diag=np.zeros(NS)):
    M=gen(p,q,eps)[0]-np.diag(diag)[None]; E=expM(M,beta)
    return np.log(np.real(np.einsum('i,qij,j->',pi,E,np.ones(NS)))/Nq)
def bound(lp,aH,gP,beta,J=1.0,nu_u=16,ret=False,wP=1.0):
    p=np.exp(np.clip(lp,-12,5)); l0,lb,lf,nu,la,mu,ki,ko=p
    nB=1/np.expm1(beta); nP=1/np.expm1(beta*wP); gref=gP*np.sqrt(2*nP+1); wt=wP/(2*nP+1)
    pi=statd(p); L0=lnZ(p,beta,pi); h=1e-5
    n=[(lnZ(p,beta,pi,eps=np.eye(7)[k]*h)-lnZ(p,beta,pi,eps=-np.eye(7)[k]*h))/(2*h) for k in range(7)]
    T=[-(lnZ(p,beta,pi,diag=np.eye(NS)[k]*h)-lnZ(p,beta,pi,diag=-np.eye(NS)[k]*h))/(2*h) for k in range(NS)]
    out=gen(p,np.zeros(1))[1].copy(); out[1]-=nu; out[2]-=nu     # forgetting is not a hop
    ref=[J,J,J,gref,gref,J,J]; rate=[l0,lb,lf,la,mu,ki,ko]
    lndq=sum(n[k]*np.log(rate[k]/ref[k]) for k in range(7))-sum(T[s]*(out[s]-2*J) for s in range(NS))
    texc=sum(T[s] for s in EXC)
    u=np.linspace(0,beta/2,nu_u); M=gen(p,q)[0]; Z=np.exp(L0); r=[]
    for uu in u:
        A=expM(M,uu).sum(0)/Nq; B=expM(M,beta-uu).sum(0)/Nq; r.append(np.real(pi@A@B@np.ones(NS))/Z)
    Db=(nB+1)*np.exp(-u)+nB*np.exp(u); ES=beta*2*aH*(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(Db*np.array(r),u)
    mbF=L0+2*J*beta+ES-lndq-wt*texc
    chi0=(n[0]+n[1]+n[2]+n[5]+n[6])/beta; chiP=(n[3]+n[4])/beta
    return (-mbF/beta,chi0,chiP) if ret else -mbF/beta
def solve(aH,gP,beta,warm=None,J=1.0,wP=1.0):
    starts=[warm] if warm is not None else []
    starts+= [np.log(s) for s in [(1,1,1,1,0.1,0.5,1.5,0.5),(0.3,3,0.2,0.3,0.1,0.5,1.5,0.3)]]
    best=None
    for s in starts:
        r=minimize(lambda x:bound(x,aH,gP,beta,J=J,wP=wP),s,method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-7,maxiter=900,maxfev=900))
        if best is None or r.fun<best.fun: best=r
    F,c0,cP=bound(best.x,aH,gP,beta,ret=True,J=J,wP=wP); return dict(F=F,chi0=c0,chiP=cP,x=best.x)
if __name__=='__main__':
    import sys, pickle
    from scipy.special import ive
    # check: gP->0 reduces to Holstein loop bound; free walk at aH=0,gP=0 gives -ln I0(2 beta)/beta
    b=1.0; p=np.log([1,1,1,1,1e-9,1,1,1])
    print('free-walk check',round(bound(p,0.0,1e-9,b),5),'exact',round(-np.log(ive(0,2*b))/b-2,5))
