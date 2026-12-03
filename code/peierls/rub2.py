import numpy as np
from rub import *
from gr import golden
T=300*kB
for tm,dt in [(300.0,0.02),(600.0,0.04)]:
    r=solve(aH,T,gP=gP,wP=wP,J=J,tmax=tm,dt=dt); print('tmax',tm,'dt',dt,'mu',round(r['mu'],3),flush=True)
r=solve(0.0,T,gP=gP,wP=wP,J=J,tmax=600.0,dt=0.02)
print('Peierls only: closure',round(r['mu'],3),' golden rule',round(golden(gP,T,J=J,w0=wP,Nk=1500,eta=0.004),3),flush=True)
r=solve(aH,T,gP=gP/np.sqrt(2),wP=wP,J=J,tmax=600.0,dt=0.02); print('half E_P: mu',round(r['mu'],3),'=',round(r['mu']*mu_unit,1),'cm2/Vs',flush=True)
