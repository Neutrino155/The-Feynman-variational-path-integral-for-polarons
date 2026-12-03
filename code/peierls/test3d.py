import numpy as np, time
from lat3d import Lattice, solve
from rub import J,EH,wP,gP,kB
T=300*kB
# 1D reduction: one b bond
lat1=Lattice([[1,0,0]],[('b',[1],J,gP,'b')])
t0=time.time(); r=solve(lat1,EH,T,wP,Nk=400,Nq=128,dirs=(0,)); print('1D new closure mu_b',round(r['dirs'][0]['mu'],3),'f/g',round(r['f']/r['g'],3),round(time.time()-t0),'s',flush=True)
lat0=Lattice([[1,0,0]],[('b',[1],J,gP,'b')])
r=solve(lat0,1e-12,T,wP,Nk=400,Nq=128,dirs=(0,)); print('1D Peierls only new closure',round(r['dirs'][0]['mu'],3),'(old closure 6.405, golden rule 6.316)',flush=True)
