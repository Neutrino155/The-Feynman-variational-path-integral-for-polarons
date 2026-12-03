import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.special import k1
def Ffun(y,mu,beta): return np.logaddexp(0,-beta*(y-mu))/beta       # int_y^inf f
def density(mu,beta,spin=2):
    f=lambda k: k*k/(np.exp(np.clip(beta*(k*k/2-mu),-700,700))+1)
    return spin*quad(f,0,np.inf,limit=200)[0]/(2*np.pi**2)
def mu_of_n(n,beta):
    return brentq(lambda m: density(m,beta)-n,-200,200)
def S_vol(q,w,mu,beta,spin=2):
    epar=(w-q*q/2)**2/(2*q*q)
    return spin*(1/(2*np.pi)**3)*(2*np.pi)*(2*np.pi/q)*(Ffun(epar,mu,beta)-Ffun(epar+w,mu,beta))/(-np.expm1(-beta*w))
def mobility(n,beta,alpha=0.1,screen=None):
    mu=mu_of_n(n,beta); nB=1/np.expm1(beta)
    qTF2=0.0
    if screen is not None:
        U=screen; dn=(density(mu+1e-4,beta)-density(mu-1e-4,beta))/2e-4; qTF2=4*np.pi*U*dn
    def integrand(q):
        M2=2*np.sqrt(2)*np.pi*alpha/(q*q)/(1+qTF2/(q*q))**2
        return 4*np.pi*q*q/(2*np.pi)**3*M2*(q*q/3)*((nB+1)*S_vol(q,-1.0,mu,beta)+nB*S_vol(q,1.0,mu,beta))/n
    C0=quad(integrand,1e-6,60,limit=400,points=[0.5,1,2,4])[0]
    Gam0=beta*C0/2
    return 1/Gam0, mu
if __name__=='__main__':
    a=0.1
    for beta in [1.0,3.0]:
        fhip=3*np.sqrt(np.pi)/(2*a)*np.sinh(beta/2)/(beta**1.5*k1(beta/2))
        for n in [1e-6,1e-3,1e-1,1.0]:
            m,mu=mobility(n,beta,a); print('beta',beta,'n',n,'mu',round(m,3),'chem pot',round(mu,3),' FHIP(v=w) single',round(fhip,3))
