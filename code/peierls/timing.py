import numpy as np, time, warnings; warnings.filterwarnings('ignore')
import memB, dressed
from scipy.optimize import minimize_scalar
def t1(a,T):
    beta=1/T
    f=lambda lk: memB.bound(np.log([np.exp(lk)]*3+[1.0]),a,beta)
    r=minimize_scalar(f,bounds=(-9,1.5),method='bounded',options=dict(xatol=1e-4))
    F,chi0,ES=memB.bound(np.log([np.exp(r.x)]*3+[1.0]),a,beta,ret='full')
    return F,chi0,ES/(beta*np.sqrt(2*a)),np.exp(r.x)
if __name__=="__main__":
  t=time.time(); out=t1(1.0,0.5); print('T1 loop',out,round(time.time()-t,2),'s')
  t=time.time(); r=dressed.solve(1.0,0.5); print('closure static',round(r['mu'],4),round(time.time()-t,2),'s')
  t=time.time(); r=dressed.solve(1.0,0.5,f_fixed=out[2]*np.sqrt(2)); print('closure f fixed',round(r['mu'],4),round(time.time()-t,2),'s')
  t=time.time(); m=memB.solve(1.0,2.0); print('memB',round(m['f_ret']/np.sqrt(2),3),round(time.time()-t,1),'s')
