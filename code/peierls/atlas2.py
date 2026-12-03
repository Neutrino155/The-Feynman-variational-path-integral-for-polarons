import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, time, warnings, sys; warnings.filterwarnings('ignore')
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from dressedP import solve as solveP
from timing import t1
from scipy.optimize import minimize_scalar, minimize
log=lambda *a: print(time.strftime('%H:%M'),*a,flush=True)
FT={}
for a in [0.25,0.5,1.0,2.0,4.0]:
    for T in np.geomspace(0.05,10,40):
        F,chi0,f,k=t1(a,T); FT[(a,T)]=dict(F=F,chi0=chi0,f=f/np.sqrt(2*a))
pickle.dump(FT,open('atlasF.pkl','wb')); log('F(T) done')
try:
    from toy import disp
    Ks=np.array([0.0,0.05]); MM={}
    for a in np.geomspace(0.05,3,40):
        E,_=disp(a,Ks); MM[a]=(Ks[1]**2/2)/(E[1]-E[0]) if E[1]>E[0] else np.nan
    pickle.dump(MM,open('atlasM.pkl','wb')); log('mass done')
except Exception as e: log('mass failed',e)
from lattice import solve_mem
D=pickle.load(open('atlasC.pkl','rb')); C=D['d']; AC=D['AC']; AM=np.geomspace(0.05,4,16)
for gam in [0.5,1.0,2.0,4.0]:
    J=1/gam
    for a in AC:
        g2=2*a*J
        fr=lambda lk: -2*np.exp(lk)*(1+np.log(J/np.exp(lk)))-g2/np.sqrt(1+4*np.exp(lk))+2*J
        r1=minimize_scalar(fr,bounds=(np.log(J)-14,np.log(J)+0.5),method='bounded'); C[(gam,a)]=dict(E1=r1.fun,E2=np.nan,kap=np.exp(r1.x)/J)
    for a in AM:
        k=np.exp(minimize_scalar(lambda lk: -2*np.exp(lk)*(1+np.log(J/np.exp(lk)))-2*a*J/np.sqrt(1+4*np.exp(lk)),bounds=(np.log(J)-14,np.log(J)+0.5),method='bounded').x)
        try: rates,E=solve_mem(a,gam,1,k); C[('mem',gam,a)]=E+2*J
        except Exception: pass
    pickle.dump(dict(AC=AC,AM=AM,d=C),open('atlasC.pkl','wb')); log('C gamma',gam)
P={}
def fT(a,T): return t1(a,T)[2] if a>0 else 0.0
for a in [0.25,1.0]:
    for T in [0.5,1.0,2.0]:
        f=fT(a,T)
        for g in np.linspace(0,1.0,26): P[('g',a,T,g)]=solveP(a,T,gP=g,f_fixed=f)['mu']
pickle.dump(P,open('atlasP.pkl','wb')); log('P vs g')
for a in [0.25,1.0]:
    for g in [0.4,0.8]:
        for T in [0.5,1.0]:
            f=fT(a,T)
            for w in np.geomspace(0.1,3,25): P[('w',a,g,T,w)]=solveP(a,T,gP=g,wP=w,f_fixed=f)['mu']
pickle.dump(P,open('atlasP.pkl','wb')); log('P vs w')
for a in [0.0,0.25,1.0]:
    for T in np.geomspace(0.1,10,30):
        f=fT(a,T)
        for g in [0.0,0.4,0.8]:
            if a==0 and g==0: continue
            P[('T',a,g,T)]=solveP(a,T,gP=g,f_fixed=f)['mu']
pickle.dump(P,open('atlasP.pkl','wb')); log('P vs T')
import varP4 as V
V.Q=(2*np.pi*(np.arange(64)+0.5)/64-np.pi)
for aH in [0.0,0.5,1.5]:
    x=np.log((0.9,1.1,0.9,1,0.05,0.5,1.5,0.5,0.05,0.5,1.5,0.5, 1.0,0.8,0.8,1.2,1.2))
    for g in np.linspace(0.05,1.0,12):
        r=minimize(lambda z:V.E(z,aH,g,1.0),x,method='Powell',options=dict(xtol=1e-4,ftol=1e-9,maxfev=1200)); x=r.x; P[('E',aH,g)]=r.fun
    pickle.dump(P,open('atlasP.pkl','wb')); log('P E',aH)
log('ALL DONE')
