import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle
import dressed
from bench4 import W_tau, CHI
g=pickle.load(open('retgrid.pkl','rb')); out={}
for key,c in CHI.items():
    a,T=key; d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); Wd=d['W'].mean(0); tau=d['tau']; beta=d['beta']
    rs=dressed.solve(a,T,chi_target=c); rr=dressed.solve(a,T,chi_target=c,f_fixed=g[key]['f_ret'])
    ds=np.max(np.abs(W_tau(rs['resig'],tau,beta)/Wd-1)); dr=np.max(np.abs(W_tau(rr['resig'],tau,beta)/Wd-1))
    out[key]=dict(dev_gb=ds,dev_ret=dr,mu_gb=rs['mu'],mu_ret=rr['mu']); print(a,T,'W(tau) max dev: static GB',round(ds,3),' retarded',round(dr,3),flush=True)
pickle.dump(out,open('benchRet.pkl','wb'))
