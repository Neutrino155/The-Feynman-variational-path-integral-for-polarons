import numpy as np, time
from dressedP import solve
wH_meV=149.9; J=134.0/wH_meV; EH=106.8/wH_meV; aH=EH/(2*J); wP=117.9*0.12398/wH_meV
gP=np.sqrt(21.9/wH_meV*wP/2); kB=8.617e-2/wH_meV   # meV/K -> units of wH
mu_unit=1.602e-19/1.0546e-34*(7.18e-10)**2*1e4  # cm^2/Vs
print('J',round(J,4),'aH',round(aH,4),'wP',round(wP,4),'gP',round(gP,4),'mu_unit',round(mu_unit,3))
if __name__=='__main__':
    for gp in [0.0,gP]:
        t=time.time(); r=solve(aH,300*kB,gP=gp,wP=wP,J=J,tmax=600.0,dt=0.02)
        print('gP',round(gp,4),'mu',round(r['mu'],3),'=',round(r['mu']*mu_unit,2),'cm2/Vs  coh',round(r['mu_coh'],3),'inc',round(r['mu_inc'],4),'assist',round(r['mu_P'],4),'f/g',round(r['f']/r['g'],3),'iters',r['iters'],round(time.time()-t),'s',flush=True)
