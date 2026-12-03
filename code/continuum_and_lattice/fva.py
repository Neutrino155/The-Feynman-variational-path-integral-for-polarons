import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize

# ---------- athermal ----------
def E0(v,w,alpha):
    G=lambda t: (w**2/v**2)*t + (v**2-w**2)/v**3*(1-np.exp(-v*t))
    I=quad(lambda t: np.exp(-t)/np.sqrt(G(t)),0,np.inf,limit=200)[0]
    return 3*(v-w)**2/(4*v) - alpha/np.sqrt(np.pi)*I

def solve0(alpha, x0=(3.1,2.9)):
    f=lambda p: E0(p[0]+p[1],p[1],alpha) if p[0]>0 and p[1]>0 else 1e9
    r=minimize(f,[x0[0]-x0[1],x0[1]],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=4000))
    d,w=r.x; return d+w,w,r.fun

def mass0(v,w,alpha):
    I=quad(lambda t: t**2*np.exp(-t)/(w**2*t+(v**2-w**2)/v*(1-np.exp(-v*t)))**1.5,0,np.inf,limit=200)[0]
    return 1+alpha*v**3/(3*np.sqrt(np.pi))*I

# ---------- thermal (HB form, polaron units) ----------
def F(v,w,alpha,beta, free=False):
    A=3/beta*(np.log(v/w) - 0.5*np.log(2*np.pi*beta)*free - (np.log(np.sinh(v*beta/2))-np.log(np.sinh(w*beta/2))))
    def Gb(u):
        Y=(1+np.exp(-v*beta)-np.exp(-v*u)-np.exp(-v*(beta-u)))/(1-np.exp(-v*beta))
        return (w**2/v**2)*u*(1-u/beta) + (v**2-w**2)/v**3*Y
    D=lambda u: np.cosh(beta/2-u)/np.sinh(beta/2)
    B=alpha/np.sqrt(np.pi)*quad(lambda u: D(u)/np.sqrt(Gb(u)),0,beta/2,limit=200)[0]
    C=0.75*(v**2-w**2)/v*(1/np.tanh(v*beta/2)-2/(v*beta))
    return -(A+B+C)

def solveT(alpha,beta,x0=(3.1,2.9)):
    f=lambda p: F(p[0]+p[1],p[1],alpha,beta) if p[0]>0 and p[1]>0 else 1e9
    r=minimize(f,[x0[0]-x0[1],x0[1]],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=4000))
    d,w=r.x; return d+w,w,r.fun

def K(v,w,beta):
    R=(v**2-w**2)/(w**2*v); a2=beta**2/4+R*beta/np.tanh(beta*v/2); b=R*beta/np.sinh(beta*v/2)
    f=lambda u: np.cos(u)/(u**2+a2-b*np.cos(v*u))**1.5
    # oscillatory: integrate piecewise
    tot=0; up=0
    for k in range(4000):
        s=quad(f,up,up+2*np.pi,limit=100)[0]; tot+=s; up+=2*np.pi
        if abs(s)<1e-14*abs(tot) and k>20: break
    return tot

def mu_HB(v,w,alpha,beta):
    return 3*np.sqrt(np.pi)/(2*alpha)*np.sinh(beta/2)/beta**2.5*(w/v)**3/K(v,w,beta)

from scipy.special import erf
def Gb_fn(v,w,beta):
    def Gb(u):
        Y=(1+np.exp(-v*beta)-np.exp(-v*u)-np.exp(-v*(beta-u)))/(1-np.exp(-v*beta))
        return (w**2/v**2)*u*(1-u/beta) + (v**2-w**2)/v**3*Y
    return Gb

def F_hol(v,w,alpha,gamma,beta,n=3):
    A=n/beta*(np.log(v/w) - (np.log(np.sinh(v*beta/2))-np.log(np.sinh(w*beta/2))))
    C=(n/4)*(v**2-w**2)/v*(1/np.tanh(v*beta/2)-2/(v*beta))
    Gb=Gb_fn(v,w,beta); D=lambda u: np.cosh(beta/2-u)/np.sinh(beta/2)
    f=lambda u: D(u)*(np.sqrt(gamma/(4*np.pi*Gb(u)))*erf(np.pi*np.sqrt(Gb(u)/gamma)))**n
    B=(2*n*alpha/gamma)*quad(f,0,beta/2,limit=200)[0]
    return -(A+B+C)

def solve_hol(alpha,gamma,beta,n=3,x0=(3.1,2.9)):
    f=lambda p: F_hol(p[0]+p[1],p[1],alpha,gamma,beta,n) if p[0]>0 and p[1]>0 else 1e9
    r=minimize(f,[x0[0]-x0[1],x0[1]],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=4000))
    d,w=r.x; return d+w,w,r.fun

# ---- general response: S on the shifted contour, t = x - i beta/2 ----
def Gx(v,w,beta,x):
    R=(v**2-w**2)/(w**2*v); a2=beta**2/4+R*beta/np.tanh(beta*v/2); b=R*beta/np.sinh(beta*v/2)
    return (w**2/(v**2*beta))*(x**2+a2-b*np.cos(v*x))

def ImSigma_froh(Om,v,w,beta,modes):
    """modes: list of (alpha_j, omega_j) in reference units. Returns Im Sigma(Om) (positive)."""
    def S(x):
        G=Gx(v,w,beta,x); s=0
        for (a,om) in modes:
            s+= (2/3)*a*om**1.5/np.sqrt(np.pi)*np.cos(om*x)/np.sinh(beta*om/2)*G**-1.5
        return s
    pref = beta/2 if Om==0 else np.sinh(beta*Om/2)/Om
    f=lambda x: np.cos(Om*x)*S(x)
    tot=0; up=0; L=2*np.pi/max(1,Om,max(m[1] for m in modes),v)*2
    for k in range(20000):
        s=quad(f,up,up+L,limit=200)[0]; tot+=s; up+=L
        if up>60 and abs(s)<1e-13*max(1e-300,abs(tot)): break
        if up>4000: break
    return pref*tot

def S_real(t,v,w,beta,alpha):
    it=1j*t
    D=np.cosh(beta/2-it)/np.sinh(beta/2)
    G=(w**2/v**2)*it*(1-it/beta)+(v**2-w**2)/v**3*(np.cosh(v*beta/2)-np.cosh(v*(beta/2-it)))/np.sinh(v*beta/2)
    return 2*alpha/(3*np.sqrt(np.pi))*D*G**-1.5

def Gamma_grid(Om_grid,v,w,beta,modes):
    return np.array([ImSigma_froh(Om,v,w,beta,modes) for Om in Om_grid])

def KK_real(Om_grid,Gam):
    """Re Sigma(Om) = -(2 Om/pi) P int_0^inf Gamma(W)/(W^2-Om^2) dW, Gamma on uniform grid starting near 0.
    Uses subtraction: int Gamma(W)-Gamma(Om) over (W^2-Om^2) + Gamma(Om)*P int 1/(W^2-Om^2) over [0,Wmax]."""
    W=Om_grid; Wmax=W[-1]; out=np.zeros_like(W)
    for i,Om in enumerate(W):
        num=Gam-Gam[i]; den=W**2-Om**2
        with np.errstate(divide='ignore',invalid='ignore'):
            integ=np.where(np.abs(den)>1e-14,num/den,0.0)
        # derivative fill at singular point
        if 0<i<len(W)-1: integ[i]=(Gam[i+1]-Gam[i-1])/(W[i+1]-W[i-1])/(2*Om)
        I1=(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(integ,W)
        I2=np.log(abs((Wmax-Om)/(Wmax+Om)))/(2*Om) if Om>0 else -1/Wmax
        out[i]=-(2*Om/np.pi)*(I1+Gam[i]*I2)
    return out

def tgrid(Tmax=300.0, dt=0.004, n0=3000):
    s=np.linspace(0,1,n0+1)[1:]; t1=s**2; w1=np.gradient(t1)  # t in (0,1]
    t2=np.arange(1+dt,Tmax,dt); w2=np.full_like(t2,dt)
    t=np.concatenate([t1,t2]); wts=np.concatenate([w1,w2])
    return t,wts

def Gt_real(t,v,w,beta):
    it=1j*t
    if np.isinf(beta):
        return (w**2/v**2)*it+(v**2-w**2)/v**3*(1-np.exp(-v*it))
    return (w**2/v**2)*it*(1-it/beta)+(v**2-w**2)/v**3*(np.cosh(v*beta/2)-np.cosh(v*(beta/2-it)))/np.sinh(v*beta/2)

def Dt_real(t,om,beta):
    it=1j*t
    if np.isinf(beta): return np.exp(-om*it)
    return np.cosh(om*(beta/2-it))/np.sinh(om*beta/2)

def Sigma_direct(Om,v,w,beta,modes,Tmax=300.0,dt=0.004,eta=0.0):
    """Sigma(Om) = (1/Om) int_0^inf (e^{i Om t}-1) Im S(t) dt  (e^{-i Om t} field convention)."""
    t,wt=tgrid(Tmax,dt); G=Gt_real(t,v,w,beta)
    lg=np.log(np.abs(G))+1j*np.unwrap(np.angle(G)); Gm=np.exp(-1.5*lg)
    S=np.zeros_like(Gm)
    for (a,om) in modes: S+=(2/3)*a*om**1.5/np.sqrt(np.pi)*Dt_real(t,om,beta)*Gm
    ImS=S.imag*wt*np.exp(-eta*t)
    out=[]
    for O in np.atleast_1d(Om):
        out.append(np.sum((np.exp(1j*O*t)-1)*ImS)/O)
    return np.array(out)

def mu_contour(v,w,beta,modes,X=300.0,dx=0.002):
    """DC mobility, reference polaron units. 1/mu = (beta/2) int_0^inf S(x - i beta/2) dx."""
    x=np.arange(0,X,dx); G=Gx(v,w,beta,x); s=np.zeros_like(x)
    for (a,om) in modes:
        s+=(2/3)*a*om**1.5/np.sqrt(np.pi)*np.cos(om*x)/np.sinh(beta*om/2)*G**-1.5
    return 1/((beta/2)*(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(s,x))

def F_multi(v,w,beta,modes):
    A=3/beta*(np.log(v/w) - (np.log(np.sinh(v*beta/2))-np.log(np.sinh(w*beta/2))))
    C=0.75*(v**2-w**2)/v*(1/np.tanh(v*beta/2)-2/(v*beta))
    Gb=Gb_fn(v,w,beta); B=0
    for (a,om) in modes:
        B+=a*om**1.5/np.sqrt(np.pi)*quad(lambda u: np.cosh(om*(beta/2-u))/np.sinh(om*beta/2)/np.sqrt(Gb(u)),0,beta/2,limit=200)[0]
    return -(A+B+C)

def solve_multi(beta,modes,x0):
    f=lambda p: F_multi(p[0]+p[1],p[1],beta,modes) if p[0]>0 and p[1]>0 else 1e9
    r=minimize(f,[x0[0]-x0[1],x0[1]],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-13,maxiter=4000))
    d,w=r.x; return d+w,w,r.fun

def mu_holstein(v,w,beta,alpha,gamma,n=3,X=300.0,dx=0.002):
    x=np.arange(0,X,dx); G=Gx(v,w,beta,x); a=np.sqrt(gamma/2); g2=2*n*alpha/gamma
    I0=np.sqrt(2*np.pi/G)*erf(np.pi*np.sqrt(G/2)/a)
    I2=(I0-(2*np.pi/a)*np.exp(-np.pi**2*G/(2*a*a)))/G
    Q=g2*(a/(2*np.pi))**n*I2*I0**(n-1)   # = sum_q |M_q|^2 q_x^2 e^{-q^2 G/2}
    s=2*np.cos(x)/np.sinh(beta/2)*Q
    return 1/((beta/2)*(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(s,x))
