import numpy as np
from scipy.integrate import quad
# Holstein hopping between neighbouring sites, NIBA / golden rule in J.
# Blip phase: exp(-Q(t)), Q(t) = 2 g^2 [ (2n+1)(1-cos t) + i sin t ] * damp   (omega0=1), two independent site oscillators
def rate(g2,J,beta,gam=0.1,tmax=None):
    n=1/np.expm1(beta)
    tmax=tmax or 8/gam
    t=np.linspace(0,tmax,200001); env=np.exp(-(gam*t)**2/2)
    Q=2*g2*((2*n+1)*(1-np.cos(t)*env)+1j*np.sin(t)*env)
    f=np.exp(-Q)-np.exp(-2*g2*(2*n+1))     # subtract coherent (elastic, band) part
    return 2*J**2*(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(f.real,t)
def marcus(g2,J,beta):
    lam=2*g2; T=1/beta
    return J**2*np.sqrt(np.pi/(lam*T))*np.exp(-lam/(4*T))
if __name__=='__main__':
    for g2 in [4.0,8.0]:
        for T in [0.3,0.5,1,2,4]:
            print(g2,T, rate(g2,0.1,1/T), marcus(g2,0.1,1/T))
