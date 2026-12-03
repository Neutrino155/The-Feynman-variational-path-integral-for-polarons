import numpy as np, pickle
import dressed
out={}
TT=np.geomspace(0.3,4.5,22)
for a in [0.2,0.5,1.0,1.5,2.0,3.0]:
    for T in TT:
        try: r=dressed.solve(a,T,dim=3); out[(a,T)]=r['mu']
        except Exception as e: out[(a,T)]=np.nan
    print(a,'done',flush=True); pickle.dump(dict(TT=TT,d=out),open('dense_dmft.pkl','wb'))
