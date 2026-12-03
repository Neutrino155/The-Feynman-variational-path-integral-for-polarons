import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys, time
from tl import solve, Wp, dO
def W_tau(resig,tau,beta):
    t=tau[:,None]; x=Wp[None,:]
    num=1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta)
    return (2/np.pi*num/(1-np.exp(-x*beta))/x*dO)@resig
out={}
for a in [float(x) for x in sys.argv[1].split(',')]:
    for T in [0.5,1.0,2.0]:
        t0=time.time(); r=solve(a,T)
        d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); Wd=d['W']; tau=d['tau']; beta=d['beta']
        Wm=Wd.mean(0); We=Wd.std(0)/np.sqrt(len(Wd)); chi0_ex=d['N'].mean()/beta
        Wth=W_tau(r['resig'],tau,beta)
        out[(a,T)]=dict(mu=r['mu'],chi0=r['chi0'],chi0_ex=chi0_ex,W=Wth,Wex=Wm,tau=tau,resig=r['resig'],Gam=r['Gam'],iters=len(r['hist']))
        sh=np.max(np.abs(Wth*chi0_ex/r['chi0']/Wm-1))
        out[(a,T)]['shape_dev']=sh
        print(a,T,'shape dev (chi0-rescaled)',round(sh,4),'mu',round(r['mu'],4),'chi0 var/exact',round(r['chi0'],4),round(chi0_ex,4),' W(beta/2) theory/exact',round(Wth[-1],4),round(Wm[-1],4),' max rel dev W',round(np.max(np.abs(Wth/Wm-1)),4),'iters',len(r['hist']),'t',round(time.time()-t0),flush=True)
np.save(f'bench_{sys.argv[1]}.npy',out,allow_pickle=True)
