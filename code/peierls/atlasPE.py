import numpy as np, pickle, varP4 as V, time
from scipy.optimize import minimize
V.Q=(2*np.pi*(np.arange(96)+0.5)/96-np.pi)
P=pickle.load(open('atlasP.pkl','rb'))
for k in [k for k in P if k[0]=='E']: del P[k]
for aH in [0.0,0.5]:
    x=np.log((0.7,1.5,0.6,0.8,0.4,1.0,2.0,0.5,0.4,1.5,2.0,0.5, 1.5,0.5,0.5,1.5,1.5))
    for g in np.linspace(0.1,1.0,10):
        f=lambda z:V.E(z,aH,g,1.0)
        r=minimize(f,x,method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-10,maxfev=4000))
        r=minimize(f,r.x,method='Powell',options=dict(xtol=1e-5,ftol=1e-11,maxfev=3000)); x=r.x
        P[('E',aH,g)]=r.fun; print(time.strftime('%H:%M'),aH,round(g,2),round(r.fun+2,4),flush=True)
        pickle.dump(P,open('atlasP.pkl','wb'))
