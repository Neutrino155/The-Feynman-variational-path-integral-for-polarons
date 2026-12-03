import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from lattice import memgen, stat, cost
from scipy.optimize import minimize
Q=(2*np.pi*(np.arange(160)+0.5)/160-np.pi)[:,None]
def pret(l0,lb,lf,kap,u):
    M=memgen(1,l0,lb,lf,kap,Q); pi=stat(memgen(1,l0,lb,lf,kap)[0].real)
    w,V=np.linalg.eig(M); Vi=np.linalg.inv(V)
    a=np.einsum('i,qij->qj',pi,V); b=np.einsum('qjk,k->qj',Vi,np.ones(3))
    return np.real(np.einsum('qj,qj,uqj->u',a,b,np.exp(u[:,None,None]*w[None]))/len(Q)), pi
def F_memT(p,alpha,beta,J=1.0):
    g2=2*alpha; l0,lb,lf,kap=np.exp(np.clip(p,-12,6)); nB=1/np.expm1(beta)
    u=np.linspace(0,beta/2,240); pr,pi=pret(l0,lb,lf,kap,u)
    Db=(nB+1)*np.exp(-u)+nB*np.exp(u)
    bind=g2*(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(Db*pr,u)
    C=2*pi[0]*cost(l0,J)+pi[1:].sum()*(cost(lb,J)+cost(lf,J))
    return -2*J+C-bind
def solve_memT(alpha,beta):
    best=None
    for s in [(1,1,1,1),(0.3,3,0.3,0.3),(0.1,10,0.05,0.01),(0.05,5,0.02,0.1),(0.5,1,0.5,2)]:
        r=minimize(lambda p:F_memT(p,alpha,beta),np.log(s),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-10,maxiter=2500,maxfev=2500))
        if best is None or r.fun<best.fun: best=r
    l0,lb,lf,kap=np.exp(np.clip(best.x,-12,6)); pi=stat(memgen(1,l0,lb,lf,kap)[0].real)
    chi0=2*pi[0]*l0+pi[1:].sum()*(lb+lf)
    return dict(rates=(l0,lb,lf,kap),pi=pi,chi0=chi0,F=best.fun)
if __name__=='__main__':
    from lat_mu import solveF_T1
    from scipy.special import ive
    for a in [0.25,1.0,2.0]:
        for T in [0.5,1.0,2.0]:
            d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); ex=d['N'].mean()/d['beta']
            r=solve_memT(a,1/T); Jp,_=solveF_T1(a,1.0,1/T,1); x=2*Jp/T; c1=2*ive(1,x)/ive(0,x)
            print(a,T,'chi0 memory walk',round(r['chi0'],4),' renormalised walk',round(c1,4),' exact',round(ex,4),' rates',np.round(r['rates'],3),flush=True)
