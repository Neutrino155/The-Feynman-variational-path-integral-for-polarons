import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
from profile import solve
from tl import Wp, dO
def W_tau(resig,tau,beta):
    t=tau[:,None]; x=Wp[None,:]
    num=1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta)
    return (2/np.pi*num/(1-np.exp(-x*beta))/x*dO)@resig
proj='p' in sys.argv[1]; out={}
for a in [0.25,1.0,2.0]:
    for T in [0.5,1.0,2.0]:
        r=solve(a,T,project=proj)
        d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); Wd=d['W'].mean(0); tau=d['tau']; beta=d['beta']; c_ex=d['N'].mean()/beta
        Wth=W_tau(r['resig'],tau,beta); raw=np.max(np.abs(Wth/Wd-1))
        out[(a,T)]=dict(r,W=Wth,Wex=Wd,tau=tau,raw=raw,chi_ex=c_ex)
        print(a,T,'profile f/g',np.round(r['f']/r['g'],3),'mu',round(r['mu'],4),'(coh',round(r['mu_coh'],4),'inc',round(r['mu_inc'],4),') chi',round(r['chi_tot'],3),'exact',round(c_ex,3),' W dev',round(raw,3),flush=True)
np.save(f'bench_profile_{sys.argv[1]}.npy',out,allow_pickle=True)
