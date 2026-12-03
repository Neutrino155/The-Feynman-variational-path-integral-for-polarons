import numpy as np
from scipy.special import erf
from scipy.optimize import minimize, brentq
from scipy.integrate import quad
# polaron units hbar=omega0=m=1
def osaka_F(p,alpha,beta):
    v,w=p
    if not (v>w>0): return 1e9
    A=3/beta*(np.log(v/w)-0.5*np.log(2*np.pi*beta)-(np.log(np.sinh(v*beta/2)) - np.log(np.sinh(w*beta/2))))
    G=lambda u: w**2/v**2*u*(1-u/beta)+(v**2-w**2)/v**3*(np.cosh(v*beta/2)-np.cosh(v*(beta/2-u)))/np.sinh(v*beta/2)
    D=lambda u: np.cosh(beta/2-u)/np.sinh(beta/2)
    B=alpha/np.sqrt(np.pi)*quad(lambda u: D(u)/np.sqrt(G(u)),0,beta/2,limit=200)[0]
    C=0.75*(v**2-w**2)/v*(1/np.tanh(v*beta/2)-2/(v*beta))
    return -(A+B+C)
def vw(alpha,beta):
    r=minimize(osaka_F,[3.5,2.5],args=(alpha,beta),method='Nelder-Mead',options=dict(xatol=1e-8,fatol=1e-12))
    return r.x
def Gt(t,v,w,beta):
    it=1j*t
    return w**2/v**2*it*(1-it/beta)+(v**2-w**2)/v**3*(np.cosh(v*beta/2)-np.cosh(v*(beta/2-it)))/np.sinh(v*beta/2)
def Dt(t,beta):  # (n+1)e^{-it}+n e^{it}
    return np.cosh(beta/2-1j*t)/np.sinh(beta/2)
def Dtil(t,beta):  # (n+1)e^{-it}-n e^{it}
    return np.sinh(beta/2-1j*t)/np.sinh(beta/2)
def grid(smax=400.0,n=200001):
    u=np.linspace(0,np.sqrt(smax),n)[1:]; du=u[1]-u[0]
    s=u**2; ws=2*u*du; ws[-1]*=0.5
    s1=0.5*smax; tap=np.where(s<s1,1.0,0.5*(1+np.cos(np.pi*(s-s1)/(smax-s1))))
    return s,ws*tap   # smooth (Riesz-type) cutoff for the oscillatory 1/s tail   # trapezoid in u (integrand*2u vanishes at u=0)
S,WS=grid()
def force_power(V,alpha,v,w,beta_ph,beta_e,s=S,ws=WS):
    G=Gt(s,v,w,beta_e); D=Dt(s,beta_ph); Dl=Dtil(s,beta_ph)
    a=V*s; sq=np.sqrt(2*G); x=a/sq
    small=np.abs(x)<1e-3
    xs=np.where(small,1.0,x)
    br=np.where(small, 4/(3*np.sqrt(np.pi))*a*(2*G)**-1.5,
                erf(xs)/np.where(small,1,a)**2-2*np.exp(-xs**2)/(np.where(small,1,a)*np.sqrt(np.pi)*sq))
    F=-np.sqrt(2)*alpha*np.sum(ws*np.imag(D*br))
    ea=np.where(small, 2/(np.sqrt(np.pi)*sq)*(1-x**2/3), erf(xs)/np.where(small,1,a))
    P=-2*(alpha/np.sqrt(2))*np.sum(ws*np.real(Dl*ea))
    return F,P
if __name__=="__main__":
    for alpha,beta in [(1,3),(3,3),(1,1),(3,1)]:
        v,w=vw(alpha,beta)
        Vs=np.linspace(0.05,12,40)
        res=np.array([force_power(V,alpha,v,w,beta,beta) for V in Vs])
        i=np.argmax(res[:,0])
        print(alpha,beta,'v,w',v,w,'Vmax',Vs[i],'Fmax',res[i,0])
        for V,(F,P) in zip(Vs[::6],res[::6]): print(f"  V={V:.2f} F={F:.4f} VF={V*F:.4f} P={P:.4f}")
