import numpy as np
from scipy.special import ive
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
def F_T1(Jp,alpha,gamma,beta,n=1):
    J=1/gamma; g2=2*n*alpha/gamma; x=2*Jp*beta
    lnI0=np.log(ive(0,x))+x; r=ive(1,x)/ive(0,x)
    D=lambda u: np.cosh(beta/2-u)/np.sinh(beta/2)
    R=lambda u: (ive(0,2*Jp*u)*ive(0,2*Jp*(beta-u))/ive(0,x))**n
    I=quad(lambda u: D(u)*R(u),0,beta/2,limit=200)[0]
    return -(n/beta)*lnI0 - 2*n*Jp*r*np.log(J/Jp) - g2*I
def solveF_T1(alpha,gamma,beta,n=1):
    J=1/gamma
    r=minimize_scalar(lambda s: F_T1(J*np.exp(s),alpha,gamma,beta,n),bounds=(-25,0.5),method='bounded',options=dict(xatol=1e-9))
    return J*np.exp(r.x), r.fun
def mu_T1(Jp,alpha,gamma,beta,Nk=40000):
    J=1/gamma; g2=2*alpha/gamma; NB=1/np.expm1(beta)
    k=2*np.pi*(np.arange(Nk)+0.5)/Nk-np.pi
    nk=np.exp(2*beta*Jp*(np.cos(k)-1)); nk/=nk.mean()
    v=lambda kk: 2*J*np.sin(kk)
    chi0=np.mean(nk*2*J*np.cos(k))
    Ct=0
    for sgn,w in [(+1,NB+1),(-1,NB)]:   # emission: cos k' = cos k + w0/2J' ; absorption: minus
        c=np.cos(k)+sgn*1/(2*Jp); ok=np.abs(c)<1
        kp=np.arccos(np.clip(c,-1,1)); s=np.sqrt(1-c**2)
        for root in [kp,-kp]:
            f=np.where(ok,(v(root)-v(k))**2/(2*Jp*np.maximum(s,1e-12)),0.0)
            Ct+= w*np.mean(nk*f)   # (1/2pi)*2pi cancels: ∫dq/2pi δ -> 1/(2pi |e'|), times 2pi from delta FT
    Ct*=g2
    Gam0=beta*Ct/(2*chi0)
    return chi0/Gam0, chi0
if __name__=='__main__':
    g=1.0
    for a in [0.25,0.5,1.0]:
        for T in [0.2,0.5,1,2,5]:
            Jp,F=solveF_T1(a,g,1/T); mu,chi=mu_T1(Jp,a,g,1/T)
            print(a,T,'Jp',round(Jp,4),'F',round(F+2,4),'mu',round(mu,4),'chi0',round(chi,3))
