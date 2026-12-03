import numpy as np
from multiN import E_N, unpack
from scipy.optimize import minimize
m=np.load('multiN.npy'); rows=[]
for row in m:
    a=row[0]; w1,w2,v1,v2=row[3],row[4],row[5],row[6]
    best=None
    for f3 in [3,6,12]:
        seq=np.array([w1,v1,w2,v2,f3*v2,f3*v2*1.05])
        p0=np.log(np.diff(np.concatenate([[0],seq])))
        def obj(p):
            e=E_N(*unpack(p),a); return e if np.isfinite(e) else 1e6
        r=minimize(obj,p0,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-13,maxiter=12000,maxfev=12000))
        if best is None or r.fun<best.fun: best=r
    rows.append((a,row[1],row[2],best.fun)); print(a,row[1],row[2],best.fun,'gain2',row[1]-row[2],'gain3',row[1]-best.fun,flush=True)
np.save('multiN3.npy',np.array(rows))
