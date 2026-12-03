import numpy as np, time, varP8 as V
from scipy.optimize import minimize
V.Q=(2*np.pi*(np.arange(96)+0.5)/96-np.pi)
print('states',V.NS,flush=True)
for (aH,gP,wP),ed,prev in [((0.5,0.8,0.5),-1.6752,-1.3474),((0.0,0.8,1.0),-0.7623,-0.6776)]:
    t0=time.time(); f=lambda x:V.E(x,aH,gP,wP)
    s=np.log((0.7,1.5,0.6,0.8,0.4,1.0,2.0,0.5,0.4,1.5,2.0,0.5, 1.5,0.5,0.5,1.5,1.5))
    r=minimize(f,s,method='Powell',options=dict(xtol=1e-4,ftol=1e-9,maxfev=3000))
    r=minimize(f,r.x,method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-10,maxfev=3000))
    print(aH,gP,wP,'ED',ed,'ladder 4:',prev,'ladder 8:',round(r.fun+2,4),'err',round(r.fun+2-ed,4),round(time.time()-t0),'s',flush=True)
