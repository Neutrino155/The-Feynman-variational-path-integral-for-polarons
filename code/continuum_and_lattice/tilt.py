import numpy as np
from scipy.optimize import minimize
from lattice import cost, qgrid, dirs, stat
# Tilted (imaginary-momentum) variational bound: E(i kappa) <= -Gamma + KL rate - kappa*drift - binding
def E_tilt_T1(p,kappa,alpha,gamma,n,Q=None):
    J=1/gamma; g2=2*n*alpha/gamma
    lp,lm=np.exp(p[0]),np.exp(p[1]); lo=np.exp(p[2]) if n>1 else J
    Q=qgrid(n) if Q is None else Q
    sym=sum(2*(1-np.cos(Q[:,i])) for i in range(1,n)) if n>1 else 0
    den=1+lp*(1-np.exp(1j*Q[:,0]))+lm*(1-np.exp(-1j*Q[:,0]))+lo*sym
    bind=np.real(np.mean(1/den))
    return -2*n*J+cost(lp,J)+cost(lm,J)+(2*n-2)*cost(lo,J)-kappa*(lp-lm)-g2*bind
def solve_T1_tilt(kappa,alpha,gamma,n,x0=None):
    J=1/gamma; best=None
    starts=[x0] if x0 is not None else []
    for s in [1.0,0.3,0.03,1e-3,1e-5]: starts.append(np.log([J*s*np.exp(kappa),J*s*np.exp(-kappa),J*s]))
    for p0 in starts:
        r=minimize(lambda p:E_tilt_T1(p,kappa,alpha,gamma,n),p0,method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-13,maxiter=4000))
        if best is None or r.fun<best.fun: best=r
    return best
# biased memory walk (1D): rates for +x moves multiplied by b, -x by 1/b
def memgen_b(l0,lb,lf,kap,b,q):
    # states 0, 1(+ last), 2(- last); q array
    e=np.exp(1j*q); ei=np.exp(-1j*q); N=len(q)
    M=np.zeros((N,3,3),complex)
    M[:,0,1]=l0*b*e; M[:,0,2]=l0/b*ei; M[:,0,0]=-l0*(b+1/b)
    # from + : back (-x) rate lb/b -> 0 ; forward (+x) rate lf*b stays +; relax kap
    M[:,1,0]=lb/b*ei+kap; M[:,1,1]=lf*b*e-(lb/b+lf*b+kap)
    M[:,2,0]=lb*b*e+kap; M[:,2,2]=lf/b*ei-(lb*b+lf/b+kap)
    return M
def E_tilt_mem(p,kappa,alpha,gamma):
    J=1/gamma; g2=2*alpha/gamma
    l0,lb,lf,kap,b=np.exp(p)
    M0=memgen_b(l0,lb,lf,kap,b,np.zeros(1))[0].real; pi=stat(M0)
    rates=[(0,l0*b,+1),(0,l0/b,-1),(1,lb/b,-1),(1,lf*b,+1),(2,lb*b,+1),(2,lf/b,-1)]
    KL=sum(pi[s]*cost(r,J) for s,r,_ in rates)
    drift=sum(pi[s]*r*d for s,r,d in rates)
    q=qgrid(1)[:,0]; M=memgen_b(l0,lb,lf,kap,b,q)
    x=np.linalg.solve(np.eye(3)[None]-M,np.ones((len(q),3,1),complex))[...,0]
    bind=np.real(x@pi).mean()
    return -2*J+KL-kappa*drift-g2*bind
def solve_mem_tilt(kappa,alpha,gamma,x0s):
    best=None
    for p0 in x0s:
        r=minimize(lambda p:E_tilt_mem(p,kappa,alpha,gamma),p0,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=4000,maxfev=4000))
        if best is None or r.fun<best.fun: best=r
    return best
if __name__=='__main__':
    # free check
    for k in [0.0,0.5,1.0]:
        r=solve_T1_tilt(k,1e-9,1.0,1); print('free kappa',k,round(r.fun,6),'exact',round(-2*np.cosh(k),6))
