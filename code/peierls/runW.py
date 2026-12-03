import numpy as np, pickle
from dressedP import solve
from gr import golden
out={}
for wP in [0.5,2.0]:
    for T in [0.5,1.0,2.0]:
        g=golden(0.1,T,w0=wP); r=solve(0.0,T,gP=0.1,wP=wP)
        out[('gr',wP,T)]=(g,r['mu']); print('golden',wP,T,round(g,3),round(r['mu'],3),flush=True)
for a in [0.25,1.0]:
    for gP in [0.4,0.8]:
        for wP in [0.5,1.0,2.0]:
            for T in [0.35,0.5,0.7,1.0,1.4,2.0]:
                r=solve(a,T,gP=gP,wP=wP)
                out[(a,gP,wP,T)]=dict(mu=r['mu'],mu_coh=r['mu_coh'],mu_inc=r['mu_inc'],mu_P=r['mu_P'],spec=(r['Om'],r['sc'],r['si']) if T==1.0 else None)
                print(a,gP,wP,T,round(r['mu'],4),flush=True)
            pickle.dump(out,open('wP.pkl','wb'))
pickle.dump(out,open('wP.pkl','wb'))
