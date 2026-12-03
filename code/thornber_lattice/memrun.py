import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys, time
from memB import solve
from scipy.special import ive
sys.path.insert(0,ROOT+'/continuum_and_lattice'); from lat_mu import solveF_T1
out={}
for a in [float(x) for x in sys.argv[1].split(',')]:
    for T in [float(x) for x in sys.argv[2].split(',')]:
        t0=time.time(); r=solve(a,1/T)
        d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); ex=d['N'].mean()/d['beta']
        Jp,FT1=solveF_T1(a,1.0,1/T,1); x=2*Jp/T; cT1=2*Jp*ive(1,x)/ive(0,x)
        out[(a,T)]=dict(r,exact=ex,chiT1=cT1)
        print(a,T,'chi0 memory',round(r['chi0'],4),'T1',round(cT1,4),'exact',round(ex,4),'| rates',np.round(r['rates'],3),'t',round(time.time()-t0),flush=True)
np.save(f'memB_{sys.argv[1]}_{sys.argv[2]}.npy',out,allow_pickle=True)
