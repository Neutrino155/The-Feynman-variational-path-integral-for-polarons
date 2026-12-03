import numpy as np, sys, time
from pimc import run
from mass import fit_mass
a,beta,tmin,ns=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])
t0=time.time(); W,Nk=run(1.0,2*a,beta,ns,ns//10,64,int(1000*a+beta),60)
m,e=fit_mass(W,beta,tmin)
print('alpha',a,'beta',beta,'m*/m0',round(2*m,2),'+-',round(2*e,2),'<N>',round(Nk.mean(),1),'t',round(time.time()-t0),flush=True)
np.save(f'W_{a}_{beta}.npy',W)
