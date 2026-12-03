import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from scipy.optimize import minimize
Nq=32; q=2*np.pi*(np.arange(Nq)+0.5)/Nq-np.pi
def gen(l0,lb,lf,kap,qv,eps=np.zeros(3)):
    # states 0 relaxed, 1 came by +1, 2 came by -1 ; jump rates may be scaled by e^{eps[type]} (types: out, back, fwd)
    e=np.exp(1j*qv); ei=np.conj(e); N=len(qv); M=np.zeros((N,3,3),complex)
    a,b,c=l0*np.exp(eps[0]),lb*np.exp(eps[1]),lf*np.exp(eps[2])
    M[:,0,1]=a*e; M[:,0,2]=a*ei; M[:,0,0]=-2*l0
    M[:,1,0]=b*ei+kap; M[:,1,1]=c*e-(lb+lf+kap)
    M[:,2,0]=b*e+kap;  M[:,2,2]=c*ei-(lb+lf+kap)
    return M
def statd(rates):
    M0=gen(*rates,np.zeros(1))[0].real; A=np.vstack([M0.T,np.ones(3)]); b=np.zeros(4); b[-1]=1
    return np.linalg.lstsq(A,b,rcond=None)[0]
def expM(M,t):
    w,V=np.linalg.eig(M); Vi=np.linalg.inv(V); return np.einsum('qij,qj,qjk->qik',V,np.exp(t*w),Vi)
def lnZ(rates,beta,eps=np.zeros(3),diag=np.zeros(3),pi=None):
    pi=statd(rates) if pi is None else pi
    M=gen(*rates,q,eps); M=M-np.diag(diag)[None]
    E=expM(M,beta); return np.log(np.real(np.einsum('i,qij,j->',pi,E,np.ones(3)))/Nq)
def cost(l,J): return l*np.log(l/J)-l+J
def bound(p,alpha,beta,J=1.0,nu=40,ret=False):
    g2=2*alpha; rates=tuple(np.exp(np.clip(p,-10,5))); l0,lb,lf,kap=rates; nB=1/np.expm1(beta)
    pi=statd(rates); L0=lnZ(rates,beta,pi=pi); h=1e-5
    n=[(lnZ(rates,beta,eps=np.eye(3)[k]*h,pi=pi)-lnZ(rates,beta,eps=-np.eye(3)[k]*h,pi=pi))/(2*h) for k in range(3)]
    Tocc=[-(lnZ(rates,beta,diag=np.eye(3)[k]*h,pi=pi)-lnZ(rates,beta,diag=-np.eye(3)[k]*h,pi=pi))/(2*h) for k in range(3)]
    # E[ln dQ/dP] = sum n_type ln(rate/J) - int (Lambda_jump(s) - 2J) dt
    Lam=[2*l0,lb+lf,lb+lf]
    lndq=n[0]*np.log(l0/J)+n[1]*np.log(lb/J)+n[2]*np.log(lf/J)-sum(Tocc[s]*(Lam[s]-2*J) for s in range(3))
    # binding: returns within loop
    u=np.linspace(0,beta/2,nu)
    M=gen(*rates,q)
    Z=np.exp(L0)
    r=[]
    for uu in u:
        A=expM(M,uu).sum(0)/Nq; B=expM(M,beta-uu).sum(0)/Nq
        r.append(np.real(pi@A@B@np.ones(3))/Z)
    r=np.array(r); Db=(nB+1)*np.exp(-u)+nB*np.exp(u)
    ES=beta*g2*(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(Db*r,u)
    mbF=L0+2*J*beta+ES-lndq          # -beta F (relative), includes e^{beta Gamma} with Gamma=2J
    chi0=sum(n)/beta
    if ret=='full': return -mbF/beta, chi0, ES
    return (-mbF/beta, chi0) if ret else -mbF/beta
def solve(alpha,beta,warm=None,quick=False):
    best=None
    starts=([np.log(warm)] if warm is not None else [])+([] if (quick and warm is not None) else [np.log(s) for s in [(1,1,1,1),(0.2,5,0.1,0.1),(0.7,1,0.7,3)]])
    for p0 in starts:
        r=minimize(lambda p:bound(p,alpha,beta),p0,method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-8,maxiter=700,maxfev=700))
        if best is None or r.fun<best.fun: best=r
    F,chi0,ES=bound(best.x,alpha,beta,ret='full'); g=np.sqrt(2*alpha)
    return dict(rates=np.exp(best.x),F=F,chi0=chi0,ES=ES,f_ret=ES/(beta*g) if alpha>0 else 0.0)
if __name__=='__main__':
    from scipy.special import ive
    # check: equal rates lam (T1) -> chi0 = 2 lam I1/I0(2 lam beta) and F_T1
    lam=0.6; beta=2.0
    F,c=bound(np.log([lam,lam,lam,1.0]),0.5,beta,ret=True); x=2*lam*beta
    print('T1 check chi0',round(c,5),'expected',round(2*lam*ive(1,x)/ive(0,x),5))
    from lat_mu import solveF_T1
