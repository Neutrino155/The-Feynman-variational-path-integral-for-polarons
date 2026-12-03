import numpy as np, pickle, varP4 as V
from scipy.optimize import minimize
V.Q=(2*np.pi*(np.arange(128)+0.5)/128-np.pi)
prev=pickle.load(open('mb.pkl','rb')); out=pickle.load(open('mb3.pkl','rb'))
pts=[(0.5,0.8,0.5),(0.5,0.8,2.0),(0.5,0.4,0.5),(0.5,0.4,2.0)]
for aH,gP,wP in pts:
    f=lambda x:V.E(x,aH,gP,wP)
    best=None
    for s in [(0.5,2,0.5,0.5,0.2,0.7,1.5,0.4,0.2,0.7,1.5,0.4, 1.0,0.5,0.5,1.5,1.5),(0.7,1.5,0.6,0.8,0.4,1.0,2.0,0.5,0.4,1.5,2.0,0.5, 1.5,0.5,0.5,1.5,1.5)]:
        r=minimize(f,np.log(s),method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-10,maxiter=8000,maxfev=8000))
        r=minimize(f,r.x,method='Powell',options=dict(xtol=1e-6,ftol=1e-11,maxfev=5000))
        if best is None or r.fun<best.fun: best=r
    E2,n1,n2=V.E(best.x,aH,gP,wP,full=True); ed=prev[(aH,gP,wP)]['ED']
    out[(aH,gP,wP)]=dict(ED=ed,best=E2,one=prev[(aH,gP,wP)]['one'],two=prev[(aH,gP,wP)]['two'],n1=n1,n2=n2)
    print(aH,gP,wP,'ED',round(ed+2,4),'one-bond',round(prev[(aH,gP,wP)]['one']+2,4),'full trial',round(E2+2,4),'err',round(E2-ed,4),'occ',round(n1,3),round(n2,3),flush=True)
    pickle.dump(out,open('mb3.pkl','wb'))
