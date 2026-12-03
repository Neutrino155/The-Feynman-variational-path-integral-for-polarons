import numpy as np, sys, time
from edT import run
a=float(sys.argv[1]); N=int(sys.argv[2]); M=int(sys.argv[3])
t0=time.time(); res=run(N,M,np.sqrt(2*a),1.0,[2.0,1.0,0.5])
for beta,r in res.items():
    print(a,N,M,'T',1/beta,'F',round(r['F'],4),'chi0',round(r['kin'],4),'Drude',round(r['D'],4),flush=True)
np.save(f'ed_{a}_{N}_{M}.npy',{b:dict(F=r['F'],kin=r['kin'],D=r['D'],Om=r['Om'][np.abs(r['wt'])>1e-12],wt=r['wt'][np.abs(r['wt'])>1e-12]) for b,r in res.items()},allow_pickle=True)
print('t',round(time.time()-t0))
