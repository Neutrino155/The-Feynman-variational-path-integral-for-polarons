import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from scipy.special import erf
from scipy.optimize import minimize
from scipy.integrate import quad
sg=np.linspace(0,np.sqrt(40),4000); u=sg**2; u[0]=1e-12; du=2*sg*np.gradient(sg)
def Ebound(p,alpha,kap):
    d,w,V=np.exp(p[0]),np.exp(p[1]),p[2]; v=w+d
    G=(w/v)**2*u+(v*v-w*w)/v**3*(1-np.exp(-v*u))
    if abs(V)<1e-8: f=2/np.sqrt(2*np.pi*G)
    else: f=erf(V*u/np.sqrt(2*G))/(V*u)
    B=alpha/np.sqrt(2)*np.sum(np.exp(-u)*f*du)
    return 3*(v-w)**2/(4*v)+V*V/2-kap*V-B
def solve(alpha,kap,p0):
    r=minimize(lambda p:Ebound(p,alpha,kap),p0,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=4000))
    return r
if __name__=='__main__':
    from fva import solve0, mass0
    out={}
    for a in [1.0,3.0,5.0,7.0]:
        v,w,E0=solve0(a,(3.2+a/2,3)); MF=mass0(v,w,a)
        p=np.array([np.log(v-w),np.log(w),0.0]); ks=np.linspace(0,1.2,13); E=[];Vs=[]
        for k in ks:
            r=solve(a,k,p); p=r.x; E.append(r.fun); Vs.append(r.x[2])
        E=np.array(E)
        c=np.polyfit(ks**2,E,4)       # E = c4 k^8 + ... + c0
        M=-1/(2*c[-2])
        out[a]=dict(k=ks,E=E,V=np.array(Vs),E0=E0,M=M,MF=MF,c=c)
        print(a,'E0 bound',round(E[0],5),'Feynman',round(E0,5),' mass from tilt',round(M,4),' Feynman mass formula',round(MF,4),flush=True)
    np.save('frohK.npy',out,allow_pickle=True)
