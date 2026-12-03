import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np
from scipy.special import ive
from scipy.optimize import minimize_scalar
def F2(f,g,J,beta,nu=400):
    nB=1/np.expm1(beta); Jt=J*np.exp(-f*f*(2*nB+1))
    u=np.linspace(1e-6,beta/2,nu); x=2*Jt
    r=ive(0,x*u)*ive(0,x*(beta-u))/ive(0,x*beta)          # exponentials cancel
    Db=(nB+1)*np.exp(-u)+nB*np.exp(u)
    Bres=(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(Db*r,u)
    Pinf=2*f*f*(2*nB+1)
    inc=(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)((np.exp(-Pinf+2*f*f*Db)-np.exp(-Pinf))*r,u)
    band=-(np.log(ive(0,2*beta*Jt))+2*beta*Jt)/beta
    return band+f*f-2*g*f-(g-f)**2*Bres-2*J*J*inc
def opt(g,J,beta):
    fs=np.linspace(0,g,121); v=[F2(f,g,J,beta) for f in fs]; i=int(np.argmin(v))
    r=minimize_scalar(lambda f:F2(f,g,J,beta),bounds=(fs[max(i-1,0)],fs[min(i+1,120)]),method='bounded')
    return r.x,r.fun
def chi_target(g,J,beta,h=1e-3):
    f,_=opt(g,J,beta)
    Fp=F2(f,g,J*(1+h),beta); Fm=F2(f,g,J*(1-h),beta)
    return f,-(Fp-Fm)/(2*h)          # -J dF/dJ (envelope theorem: f fixed)
if __name__=='__main__':
    for a in [0.25,1.0,2.0]:
        g=np.sqrt(2*a)
        for T in [0.5,1.0,2.0]:
            d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); ex=d['N'].mean()/d['beta']
            f,c=chi_target(g,1.0,1/T); print(a,T,'f/g',round(f/g,3),'chi_target',round(c,4),'exact',round(ex,4),'err',round(c/ex-1,3))
