import numpy as np, warnings; warnings.filterwarnings('ignore')
from bipol import solve_bip
from fva import solve0
from scipy.optimize import brentq
rows=[]
for a in [6.5,7,7.5,8,9,10,11,12]:
    Ep=solve0(a,(3.2+a/2,3))[2]
    g=lambda eta: solve_bip(a,eta).fun-2*Ep
    d0=g(0.0)
    if d0>0: rows.append((a,np.nan,d0)); print(a,'unbound at eta=0',d0,flush=True); continue
    hi=0.3
    while g(hi)<0 and hi<0.9: hi+=0.1
    etac=brentq(g,0.0,hi,xtol=1e-3)
    rows.append((a,etac,d0)); print(a,'eta_c',etac,'binding at eta=0',d0,flush=True)
np.save('bipscan.npy',np.array(rows))
