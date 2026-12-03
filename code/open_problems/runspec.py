import sys,json; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from spectra import *
import warnings; warnings.filterwarnings('ignore')
a=float(sys.argv[1]); sc=sys.argv[2]=='1'
t,wt=tgrid(2000,200001)
Om=np.concatenate([np.linspace(0.02,0.98,25),np.linspace(1.0005,25,1600),np.linspace(25.05,60,250)])
Sig,p=fhip(a,Om,t,wt); r0=sigma(Om,Sig)
out=dict(alpha=a,v=p[0],w=p[1],E=p[2],Om=Om.tolist(),fhip=r0.tolist())
if sc:
    rs,S2=selfconsistent(a,Om,t,wt,iters=30,verbose=True); out['sc']=rs.tolist()
json.dump(out,open(f'spec_{a}.json','w'))
print('done',a)
