import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import sys, numpy as np, time
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from ed import ed
from lattice import solve_mem
from scipy.optimize import minimize_scalar
out=[]
for a in [0.1,0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.5,3.0,3.5,4.0]:
    g=np.sqrt(2*a)
    N,M=(8,10) if a<=1.0 else ((6,14) if a<=2.0 else (6,18))
    E,D=ed(N,M,g,1.0); E2,_=ed(N,M+2,g,1.0) if D<120000 else (E,0)
    out.append((a,E+2,abs(E2-E))); print('ED',a,N,M,round(E+2,5),'cutoff chg',round(abs(E2-E),5),time.strftime('%H:%M'),flush=True)
    np.save(ROOT+'/prl/ed1d.npy',np.array(out))
aa=np.linspace(0.1,4.2,40); res=[]
for a in aa:
    f=lambda lk: -2*np.exp(lk)*(1+np.log(1/np.exp(lk)))-2*a/np.sqrt(1+4*np.exp(lk))+2
    lk=np.linspace(-14,0.5,3000); e=f(lk); i=np.argmin(e); E1=e[i]; Jp=np.exp(lk[i])
    rates,E=solve_mem(a,1.0,1,Jp); res.append((a,E1,min(E+2,E1)))
    np.save(ROOT+'/prl/dense_gs.npy',np.array(res))
print('MEM done',time.strftime('%H:%M'),flush=True)
