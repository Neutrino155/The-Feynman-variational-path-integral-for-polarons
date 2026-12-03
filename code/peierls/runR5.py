import numpy as np, pickle, time, varP5 as V
from scipy.optimize import minimize
V.Q=(2*np.pi*(np.arange(64)+0.5)/64-np.pi)
print('states',V.NS,flush=True)
ED={(0.5,0.8,0.5):-1.6752,(0.0,0.8,1.0):-0.7623}; R3={(0.5,0.8,0.5):-1.3474,(0.0,0.8,1.0):-0.6776}
out={}
for (aH,gP,wP),ed in ED.items():
    t0=time.time(); f=lambda x:V.E(x,aH,gP,wP)
    s=np.log((0.7,1.5,0.6,0.8,0.4,1.0,2.0,0.5,0.4,1.5,2.0,0.5, 1.5,0.5,0.5,1.5,1.5))
    r=minimize(f,s,method='Powell',options=dict(xtol=1e-4,ftol=1e-9,maxfev=2500))
    r=minimize(f,r.x,method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-10,maxfev=2500))
    out[(aH,gP,wP)]=dict(R5=r.fun,R3=R3[(aH,gP,wP)],ED=ed-2)
    print(aH,gP,wP,'ED',round(ed,4),'R=3',round(R3[(aH,gP,wP)]+2,4),'R=5',round(r.fun+2,4),'err',round(r.fun+2-ed,4),round(time.time()-t0),'s',flush=True)
    pickle.dump(out,open('r5.pkl','wb'))
