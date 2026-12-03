import numpy as np
from scipy.special import ive
from scipy.integrate import quad
from scipy.optimize import minimize

def epsgrid(n, N=None):
    N = N or {1:4000,2:400,3:64}[n]
    q = 2*np.pi*(np.arange(N)+0.5)/N
    e1 = 2*(1-np.cos(q))
    if n==1: return e1
    if n==2: return (e1[:,None]+e1[None,:]).ravel()
    return (e1[:,None,None]+e1[None,:,None]+e1[None,None,:]).ravel()
EG={}
def eg(n):
    if n not in EG: EG[n]=epsgrid(n)
    return EG[n]

def cost(l,J): return l*np.log(l/J)-l+J if l>0 else J

def E_T1(Jp,alpha,gamma,n):
    J=1/gamma; g2=2*n*alpha/gamma
    return -2*n*J + 2*n*cost(Jp,J) - g2*np.mean(1/(1+Jp*eg(n)))

def solve_T1(alpha,gamma,n):
    J=1/gamma
    best=min((E_T1(J*x,alpha,gamma,n),x) for x in np.logspace(-8,0.3,120))
    r=minimize(lambda p: E_T1(J*np.exp(p[0]),alpha,gamma,n),[np.log(best[1])],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-14))
    return np.exp(r.x[0])*J, r.fun

def E_clock(p,alpha,gamma,n):
    J=1/gamma; g2=2*n*alpha/gamma
    l1,l2,k12,k21=np.exp(p)
    pi=np.array([k21,k12])/(k12+k21)
    e=eg(n)
    # pi^T (I-K+eL)^{-1} 1 with K=[[-k12,k12],[k21,-k21]]
    a=1+k12+e*l1; d=1+k21+e*l2; b=-k12; c=-k21
    det=a*d-b*c
    # inverse * ones: [ (d-b), (a-c) ]/det
    v1=(d-b)/det; v2=(a-c)/det
    Eint=-g2*np.mean(pi[0]*v1+pi[1]*v2)
    return -2*n*J+2*n*(pi[0]*cost(l1,J)+pi[1]*cost(l2,J))+Eint

def solve_clock(alpha,gamma,n,Jp):
    J=1/gamma; best=None
    for l2f in [1e-4,1e-2,0.1]:
      for kk in [0.1,1,5]:
        for kr in [0.3,1,3]:
          p0=np.log([max(Jp,1e-9)*1.5 if Jp>0 else J, J*l2f, kk, kk*kr])
          r=minimize(lambda p:E_clock(p,alpha,gamma,n),p0,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-13,maxiter=6000,maxfev=6000))
          if best is None or r.fun<best.fun: best=r
    return np.exp(best.x),best.fun

def dirs(n):
    D=[]
    for i in range(n): D+= [np.eye(n)[i], -np.eye(n)[i]]
    return np.array(D)   # 2n x n
QG={}
def qgrid(n):
    if n not in QG:
        N={1:2000,2:200,3:40}[n]; q=2*np.pi*(np.arange(N)+0.5)/N
        if n==1: Q=q[:,None]
        elif n==2: Q=np.stack(np.meshgrid(q,q,indexing='ij'),-1).reshape(-1,2)
        else: Q=np.stack(np.meshgrid(q,q,q,indexing='ij'),-1).reshape(-1,3)
        QG[n]=Q
    return QG[n]

def memgen(n,l0,lb,lf,kap,Q=None):
    """tilted generator M(q) for memory walk; states 0..2n (0 relaxed, k=1..2n came by dir k-1). returns (nq,S,S)"""
    D=dirs(n); S=2*n+1
    Q=np.zeros((1,n)) if Q is None else Q
    ph=np.exp(1j*Q@D.T)          # nq x 2n  e^{iq.e_k}
    back=lambda k: k^1           # index of opposite direction (pairs 2i,2i+1)
    M=np.zeros((Q.shape[0],S,S),complex)
    for k in range(2*n):
        M[:,0,k+1]=l0*ph[:,k]
    M[:,0,0]=-2*n*l0
    for k in range(2*n):
        s=k+1; b=back(k)
        M[:,s,0]+=lb*ph[:,b]+kap
        for j in range(2*n):
            if j==b: continue
            M[:,s,j+1]+=lf*ph[:,j]
        M[:,s,s]+=-(lb+(2*n-1)*lf+kap)
    return M

def stat(M0):
    w,v=np.linalg.eig(M0.T); i=np.argmin(abs(w)); p=np.real(v[:,i]); return p/p.sum()

def E_mem(p,alpha,gamma,n):
    J=1/gamma; g2=2*n*alpha/gamma
    l0,lb,lf,kap=np.exp(p)
    M0=memgen(n,l0,lb,lf,kap)[0].real; pi=stat(M0)
    C=2*n*pi[0]*cost(l0,J)+pi[1:].sum()*(cost(lb,J)+(2*n-1)*cost(lf,J))
    Q=qgrid(n); M=memgen(n,l0,lb,lf,kap,Q); S=2*n+1
    A=np.eye(S)[None]-M
    x=np.linalg.solve(A,np.ones((Q.shape[0],S,1),complex))[...,0]
    ret=np.real(x@pi).mean()
    return -2*n*J+C-g2*ret

def solve_mem(alpha,gamma,n,Jp):
    best=None
    for lbf in [1,3,10]:
      for kf in [0.3,1,3]:
        for lff in [1,0.3]:
          p0=np.log([max(Jp,1e-6),max(Jp,1e-6)*lbf,max(Jp,1e-6)*lff,kf])
          r=minimize(lambda p:E_mem(p,alpha,gamma,n),p0,method='Nelder-Mead',options=dict(xatol=1e-8,fatol=1e-12,maxiter=3000,maxfev=3000))
          if best is None or r.fun<best.fun: best=r
    return np.exp(best.x),best.fun
