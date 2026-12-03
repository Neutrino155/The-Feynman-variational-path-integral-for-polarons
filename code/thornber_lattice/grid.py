import numpy as np, time, os, warnings; warnings.filterwarnings('ignore')
import memB, dressed
from tl import Wp
AL=[0.1,0.25,0.5,0.75,1.0,1.5,2.0,3.0]; TS=[0.25,0.35,0.5,0.7,1.0,1.4,2.0,3.0]
fn='grid.npy'; res=np.load(fn,allow_pickle=True).item() if os.path.exists(fn) else {}
keep=Wp<=30; t0=time.time()
for a in AL:
    warm=None
    for T in TS:
        if (a,T) in res: warm=res[(a,T)]['rates']; continue
        if time.time()-t0>250: break
        m=memB.solve(a,1/T,warm=warm,quick=warm is not None); warm=m['rates']
        r=dressed.solve(a,T,chi_target=m['chi0'])
        res[(a,T)]=dict(rates=m['rates'],chi0=m['chi0'],mu=r['mu'],mu_inc=r['mu_inc'],mu_coh=r['mu_coh'],f=r['f']/r['g'],resig=r['resig'][keep][::4],W=Wp[keep][::4])
        np.save(fn,res,allow_pickle=True)
        print(a,T,'chi0',round(m['chi0'],4),'mu',round(r['mu'],4),'inc',round(r['mu_inc'],4),'f/g',round(r['f']/r['g'],2),'t',round(time.time()-t0),flush=True)
print('done',len(res),'/',len(AL)*len(TS))
