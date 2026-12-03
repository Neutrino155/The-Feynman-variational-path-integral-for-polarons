import numpy as np, json, sys
from scipy.optimize import minimize, brentq
from scipy.integrate import quad
from tf import Gt, grid, force_power as fp1
# units: hbar = m_band = omega_ref = 1. branches: list of (alpha_j, omega_j)
def G1E(u,v,w,beta):
    return w**2/v**2*u*(1-u/beta)+(v**2-w**2)/v**3*(np.cosh(v*beta/2)-np.cosh(v*(beta/2-u)))/np.sinh(v*beta/2)
def F_multi(p,br,beta):
    v,w=p
    if not (v>w>0): return 1e9
    A=3/beta*(np.log(v/w)-0.5*np.log(2*np.pi*beta)-(np.log(np.sinh(v*beta/2))-np.log(np.sinh(w*beta/2))))
    C=0.75*(v**2-w**2)/v*(1/np.tanh(v*beta/2)-2/(v*beta))
    B=0
    for a,om in br:
        bj=om*beta
        B+=om*a/np.sqrt(np.pi)*quad(lambda x: np.cosh(bj/2-x)/np.sinh(bj/2)/np.sqrt(om*G1E(x/om,v,w,beta)),0,bj/2,limit=200)[0]
    return -(A+B+C)
def vw_multi(br,beta,x0=(3.5,2.5)):
    best=None
    for x in [x0,(2,1.5),(5,3),(1.5,1.0)]:
        r=minimize(F_multi,x,args=(br,beta),method='Nelder-Mead',options=dict(xatol=1e-8,fatol=1e-12))
        if best is None or r.fun<best.fun: best=r
    return best.x
S,WS=grid(1600,400001)
def fp_multi(V,br,v,w,bL,bE):
    # each branch evaluated in its own units, then converted to omega_ref units
    F=P=0
    for a,om in br:
        G=om*Gt(S/om,v,w,bE)            # electron MSD in branch units, at electron temperature
        from tf import Dt,Dtil
        from scipy.special import erf
        D=Dt(S,bL*om); Dl=Dtil(S,bL*om); Vj=V/np.sqrt(om)
        aa=Vj*S; sq=np.sqrt(2*G); x=aa/sq; small=np.abs(x)<1e-3; xs=np.where(small,1.0,x)
        brk=np.where(small,4/(3*np.sqrt(np.pi))*aa*(2*G)**-1.5, erf(xs)/np.where(small,1,aa)**2-2*np.exp(-xs**2)/(np.where(small,1,aa)*np.sqrt(np.pi)*sq))
        Fj=-np.sqrt(2)*a*np.sum(WS*np.imag(D*brk))
        ea=np.where(small,2/(np.sqrt(np.pi)*sq)*(1-x**2/3),erf(xs)/np.where(small,1,aa))
        Pj=-2*(a/np.sqrt(2))*np.sum(WS*np.real(Dl*ea))
        F+=om**1.5*Fj; P+=om**2*Pj
    return F,P
def scan(br,beta,Vs,label):
    v,w=vw_multi(br,beta); rows=[]
    for V in Vs:
        F0,P0=fp_multi(V,br,v,w,beta,beta)
        h=lambda Te: -fp_multi(V,br,v,w,beta,1/Te)[1]-V*fp_multi(V,br,v,w,beta,1/Te)[0]
        Ts=1/beta*np.array([0.5,0.7,0.85,1,1.2,1.5,2,3,5,8,12,20,35,60,100,200,400])
        hv=[h(T) for T in Ts]; Te=np.nan
        for i in range(len(Ts)-1):
            if hv[i]*hv[i+1]<0: Te=brentq(h,Ts[i],Ts[i+1],xtol=1e-4*Ts[i]); break
        F1=fp_multi(V,br,v,w,beta,1/Te)[0] if np.isfinite(Te) else np.nan
        rows.append([V,F0,Te,F1]); print(label,f'V={V:.3f} F_TF={F0:.5f} Te={Te:.4f} F_EB={F1:.5f}',flush=True)
    return dict(v=v,w=w,rows=rows)
if __name__=='__main__':
    # check: single branch with omega=1 reproduces tf.py
    v,w=vw_multi([(1.0,1.0)],3.0); print('check',fp_multi(1.0,[(1.0,1.0)],v,w,3,3),fp1(1.0,1.0,v,w,3,3,S,WS))
    # rescaling check: branch (alpha,omega=2) in ref units vs own units
    v2,w2=vw_multi([(1.0,2.0)],1.5); print('scale vw',v2,w2,'own',vw_multi([(1.0,1.0)],3.0)*2)
