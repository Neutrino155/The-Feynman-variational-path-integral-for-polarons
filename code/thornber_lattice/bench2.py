import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
from dressed import solve
from tl import Wp, dO
def W_tau(resig,tau,beta):
    t=tau[:,None]; x=Wp[None,:]
    num=1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta)
    return (2/np.pi*num/(1-np.exp(-x*beta))/x*dO)@resig
out={}
import sys
kw=dict(project='p' in sys.argv[1],deph_freq='d' in sys.argv[1])
for a in [0.25,1.0,2.0]:
    for T in [0.5,1.0,2.0]:
        r=solve(a,T,**kw)
        d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); Wd=d['W'].mean(0); tau=d['tau']; beta=d['beta']; c_ex=d['N'].mean()/beta
        Wth=W_tau(r['resig'],tau,beta)
        sh=np.max(np.abs(Wth*c_ex/r['chi_tot']/Wd-1)); raw=np.max(np.abs(Wth/Wd-1))
        out[(a,T)]=dict(r,W=Wth,Wex=Wd,tau=tau,shape=sh,raw=raw,chi_ex=c_ex)
        print(a,T,'f/g',round(r['f']/r['g'],2),'mu',round(r['mu'],4),'(coh',round(r['mu_coh'],4),'inc',round(r['mu_inc'],4),') chi tot/exact',round(r['chi_tot'],3),round(c_ex,3),' W dev raw',round(raw,3),'shape',round(sh,3),'it',r['iters'],flush=True)
np.save(f'bench_dressed_{sys.argv[1]}.npy',out,allow_pickle=True)
