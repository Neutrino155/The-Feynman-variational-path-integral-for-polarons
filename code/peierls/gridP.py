import numpy as np, pickle
from dressedP import solve
AH=[0.0,0.25,1.0,2.0]; GP=[0.0,0.2,0.4,0.8]; TT=[0.35,0.5,0.7,1.0,1.4,2.0]
res={}
for a in AH:
    for g in GP:
        if a==0 and g==0: continue
        for T in TT:
            try: r=solve(a,T,gP=g)
            except Exception as e: print('fail',a,g,T,e,flush=True); continue
            res[(a,g,T)]=dict(mu=r['mu'],mu_coh=r['mu_coh'],mu_inc=r['mu_inc'],mu_P=r['mu_P'],f=r['f'],
                               spec=(r['Om'],r['sc'],r['si']) if T==1.0 else None)
            print(a,g,T,round(r['mu'],4),flush=True)
        pickle.dump(res,open('gridP.pkl','wb'))
