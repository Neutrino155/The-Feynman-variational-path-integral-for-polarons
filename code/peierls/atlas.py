import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, time, warnings, sys; warnings.filterwarnings('ignore')
sys.path.insert(0,ROOT+'/continuum_and_lattice')
import memB, dressed
from dressedP import solve as solveP
from timing import t1
log=lambda *a: print(time.strftime('%H:%M'),*a,flush=True)
def spec(r):
    Om=r.get('Om'); 
    if Om is None: return None
    m=Om<20; idx=np.where(m)[0][::max(1,int(m.sum()/2500))]
    return (Om[idx],r['sc'][idx],r['si'][idx])
# A: Holstein mobility map (retarded dressing from the renormalised-walk loop bound)
AL=np.geomspace(0.05,4,30); TT=np.geomspace(0.1,10,30); A={}
SP=[(0.1,0.2),(0.1,1.0),(0.1,5.0),(1.0,0.2),(1.0,1.0),(1.0,5.0),(2.5,0.2),(2.5,1.0),(2.5,5.0)]
for a in AL:
    for T in TT:
        F,chi0,f,k=t1(a,T)
        try: r=dressed.solve(a,T,f_fixed=f)
        except Exception as e: r=dict(mu=np.nan,mu_coh=np.nan,mu_inc=np.nan,chi_coh=np.nan)
        A[(a,T)]=dict(F=F,chi0=chi0,f=f/np.sqrt(2*a),kap=k,mu=r['mu'],coh=r.get('mu_coh'),inc=r.get('mu_inc'),chic=r.get('chi_coh',np.nan))
    pickle.dump(dict(AL=AL,TT=TT,d=A),open('atlasA.pkl','wb'))
log('A done')
S={}
for a,T in SP:
    F,chi0,f,k=t1(a,T); r=dressed.solve(a,T,f_fixed=f); S[(a,T)]=dict(spec=(r['Om'],r['sc'],r['si']) if 'Om' in r else None,res=r.get('resig'))
pickle.dump(S,open('atlasS.pkl','wb')); log('spectra done')
# B: adiabaticity
GG=np.geomspace(0.2,5,24); B={}
for a in [0.5,1.0,2.0]:
    for T in [0.5,1.0,2.0]:
        for g in GG:
            J=1/g
            try: r=dressed.solve(a,T,J=J); B[(a,T,g)]=r['mu']
            except Exception: B[(a,T,g)]=np.nan
pickle.dump(dict(GG=GG,d=B),open('atlasB.pkl','wb')); log('B done')
# C: statics
from lattice import solve_mem
from scipy.optimize import minimize_scalar
C={}; AC=np.geomspace(0.05,4,40)
for gam in [0.25,0.5,1.0,2.0,4.0]:
    J=1/gam; Jp=J
    for a in AC:
        g2=2*a*J
        fr=lambda lk: -2*np.exp(lk)*(1+np.log(J/np.exp(lk)))-g2/np.sqrt(1+4*np.exp(lk))+2*J
        r1=minimize_scalar(fr,bounds=(np.log(J)-14,np.log(J)+0.5),method='bounded'); k=np.exp(r1.x)
        try: rates,E=solve_mem(a,gam,1,k); E2=E+2*J
        except Exception: E2=np.nan
        C[(gam,a)]=dict(E1=r1.fun,E2=E2,kap=k/J)
    pickle.dump(dict(AC=AC,d=C),open('atlasC.pkl','wb')); log('C gamma',gam)
try:
    from toy import disp
    Ks=np.array([0.0,0.05]); MM={}
    for a in np.geomspace(0.05,3,40):
        E,_=disp(a,Ks); MM[a]=(Ks[1]**2/2)/((E[1]-E[0])) if E[1]>E[0] else np.nan
    pickle.dump(MM,open('atlasM.pkl','wb')); log('mass done')
except Exception as e: log('mass failed',e)
FT={}
for a in [0.25,0.5,1.0,2.0,4.0]:
    for T in np.geomspace(0.05,10,40):
        F,chi0,f,k=t1(a,T); FT[(a,T)]=dict(F=F,chi0=chi0,f=f/np.sqrt(2*a))
pickle.dump(FT,open('atlasF.pkl','wb')); log('F(T) done')
# D: Peierls
P={}
def fT(a,T): return t1(a,T)[2] if a>0 else 0.0
for a in [0.25,1.0]:
    for T in [0.5,1.0,2.0]:
        f=fT(a,T)
        for g in np.linspace(0,1.0,26):
            P[('g',a,T,g)]=solveP(a,T,gP=g,f_fixed=f)['mu']
log('P vs g done'); pickle.dump(P,open('atlasP.pkl','wb'))
for a in [0.25,1.0]:
    for g in [0.4,0.8]:
        for T in [0.5,1.0]:
            f=fT(a,T)
            for w in np.geomspace(0.1,3,25):
                P[('w',a,g,T,w)]=solveP(a,T,gP=g,wP=w,f_fixed=f)['mu']
log('P vs wP done'); pickle.dump(P,open('atlasP.pkl','wb'))
for a in [0.0,0.25,1.0]:
    for T in np.geomspace(0.1,10,30):
        f=fT(a,T)
        for g in [0.0,0.2,0.4,0.8]:
            if a==0 and g==0: continue
            P[('T',a,g,T)]=solveP(a,T,gP=g,f_fixed=f)['mu']
log('P vs T done'); pickle.dump(P,open('atlasP.pkl','wb'))
import varP4 as V
from scipy.optimize import minimize
V.Q=(2*np.pi*(np.arange(64)+0.5)/64-np.pi)
for aH in [0.0,0.5,1.5]:
    x=np.log((0.9,1.1,0.9,1,0.05,0.5,1.5,0.5,0.05,0.5,1.5,0.5, 1.0,0.8,0.8,1.2,1.2))
    for g in np.linspace(0.05,1.0,20):
        r=minimize(lambda z:V.E(z,aH,g,1.0),x,method='Powell',options=dict(xtol=1e-4,ftol=1e-9,maxfev=1500)); x=r.x
        P[('E',aH,g)]=r.fun
    log('P E',aH); pickle.dump(P,open('atlasP.pkl','wb'))
log('ALL DONE')
