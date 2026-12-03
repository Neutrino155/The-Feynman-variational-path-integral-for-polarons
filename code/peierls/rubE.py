import numpy as np, pickle, varP4 as V
from scipy.optimize import minimize
from rub import J,aH,wP,gP,kB
from edP import edP
V.Q=(2*np.pi*(np.arange(128)+0.5)/128-np.pi)
res={}
for M in [8,10,12]:
    E,_=edP(6,M,np.sqrt(2*aH*J),gP,J,wP=wP); print('ED N=6 M',M,round(E,5),flush=True); res['ED',M]=E
f=lambda x:V.E(x,aH,gP,wP,J=J); best=None
for s in [(0.5,2,0.5,0.5,0.05,0.3,1.5,0.4,0.05,0.3,1.5,0.4, 1.0,0.5,0.5,1.5,1.5),(0.8,1.2,0.8,0.8,0.1,0.2,1,0.5,0.1,0.2,1,0.5, 1,0.8,0.8,1,1)]:
    r=minimize(f,np.log(s),method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-11,maxiter=8000,maxfev=8000))
    r=minimize(f,r.x,method='Powell',options=dict(xtol=1e-6,ftol=1e-12,maxfev=5000))
    if best is None or r.fun<best.fun: best=r
res['bound']=best.fun; Eh=minimize(lambda x:V.E(x,aH,0.0+1e-9,wP,J=J,K2=False),np.log((0.8,1.2,0.8,0.8,1e-6,1,1,1,1e-6,1,1,1)),method='Nelder-Mead',options=dict(maxiter=6000)).fun
res['bound_holstein_only']=Eh
print('variational bound',round(best.fun,5),' Holstein-only bound',round(Eh,5),flush=True)
pickle.dump(res,open('rubE.pkl','wb'))
import loopP as L
for Tk in [300]:
    r=L.solve(aH,gP,1/(Tk*kB),J=J,wP=wP); res['F',Tk]=r['F']; print('F',Tk,'K',round(r['F'],5),'chi0',round(r['chi0'],4),'chiP',round(r['chiP'],4),flush=True)
    r0=L.solve(aH,1e-9,1/(Tk*kB),J=J,wP=wP); res['F0',Tk]=r0['F']; print('F Holstein only',round(r0['F'],5),flush=True)
pickle.dump(res,open('rubE.pkl','wb'))
