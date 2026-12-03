import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np
def kernels(g2,T,gam,tgrid):
    n=1/np.expm1(1/T); dt=tgrid[1]-tgrid[0]
    u=tgrid[:,None]-tgrid[None,:]
    C=np.where(u>0,g2*((n+1)*np.exp(-(gam+1j)*u)+n*np.exp(-(gam-1j)*u)),0)
    C=C+np.where(u==0,0.5*g2*((n+1)+n),0)      # half-weight diagonal
    return C.real*dt*dt, C.imag*dt*dt
def sample_paths(lam,tmax,nt,N,rng):
    # spin paths sigma(t) on grid starting at +1 with Poisson(lam) flips; returns sigma array (N,nt) and flip counts n(t)
    tg=np.linspace(0,tmax,nt); dt=tg[1]-tg[0]
    flips=rng.random((N,nt))<lam*dt; flips[:,0]=False
    nf=np.cumsum(flips,axis=1); sig=np.where(nf%2==0,1.0,-1.0)
    return sig,nf
def run(J,g2,T,gam,lam,tmax=6.0,nt=241,N=40000,nb=10,seed=0):
    rng=np.random.default_rng(seed); tg=np.linspace(0,tmax,nt)
    KR,KI=kernels(g2,T,gam,tg)
    num=np.zeros((nb,nt),complex); trc=np.zeros((nb,nt),complex); absw=np.zeros((nb,nt))
    for b in range(nb):
        sf,nfw=sample_paths(lam,tmax,nt,N,rng); sb,nbw=sample_paths(lam,tmax,nt,N,rng)
        xi=(sf-sb)/2; eta=(sf+sb)/2
        A=xi@KR.T + 1j*(eta@KI.T)          # A(s)=sum_u K(s,u)[ReC xi + i ImC eta]
        lnF=-2*np.cumsum(xi*A,axis=1)
        w=(1j*J/lam)**nfw*(-1j*J/lam)**nbw*np.exp(2*lam*tg)[None,:]*np.exp(lnF)
        diag=(sf==sb)
        num[b]=np.mean(w*diag*(sf>0),axis=0); trc[b]=np.mean(w*diag,axis=0); absw[b]=np.mean(np.abs(w)*diag,axis=0)
    P1=num.real/np.maximum(trc.real,1e-12)
    return tg,P1.mean(0),P1.std(0)/np.sqrt(nb),trc.real.mean(0),(trc.real.mean(0)/absw.mean(0))
if __name__=='__main__':
    import sys; sys.path.insert(0,ROOT+'/heom')
    from heom import run as heom_run
    J,g2,T,gam=0.5,2.0,1.0,0.1
    ts,rs,_=heom_run(J,g2,T,gam,14,np.array([[1,0],[0,0]],complex),6.0,0.01)
    for lam in [0.25,0.5,1.0]:
        tg,P,err,tr,sgn=run(J,g2,T,gam,lam)
        idx=[40,80,120,160,200,240]
        print('lam',lam,' t',np.round(tg[idx],1),'\n  P1 MC',np.round(P[idx],3),'+-',np.round(err[idx],3),'\n  P1 HEOM',np.round(np.interp(tg[idx],ts,rs[:,0,0].real),3),'\n  trace',np.round(tr[idx],3),' avg sign',np.round(sgn[idx],3),flush=True)
