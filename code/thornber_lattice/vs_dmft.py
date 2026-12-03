import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
import dressed
from tl import Wp
d=np.load(ROOT+'/dmft_comparison/mu_scan.npy',allow_pickle=True).item(); al=d['al']; Ts=d['Ts']; mu=d['mu']; mu2=d['mu2']
out={}
for a in [0.2,0.5,1.0,1.5,2.0,3.0]:
    i=al.index(a)
    for j,T in enumerate(Ts):
        if T<0.4 or j%2: continue
        r=dressed.solve(a,T,dim=3)
        md=mu2[i,j] if np.isfinite(mu2[i,j]) else mu[i,j]; ok=not (np.isfinite(mu2[i,j]) and abs(mu2[i,j]/mu[i,j]-1)>0.2)
        out[(a,T)]=dict(var=r['mu'],inc=r['mu_inc'],dmft=md,ok=ok,f=r['f']/r['g'])
        print(a,round(T,3),'variational',round(r['mu'],4),'(inc',round(r['mu_inc'],4),', f/g',round(r['f']/r['g'],2),') DMFT',round(md,4),'' if ok else '(DMFT not converged)',flush=True)
np.save('vs_dmft.npy',out,allow_pickle=True)
