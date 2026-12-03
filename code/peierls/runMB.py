import numpy as np, pickle, varP4 as V
from scipy.optimize import minimize
from edP import edP
V.Q=(2*np.pi*(np.arange(128)+0.5)/128-np.pi)
pts=[(0.0,0.4,1.0),(0.0,0.8,1.0),(0.5,0.4,1.0),(0.5,0.8,1.0),(1.5,0.8,1.0),(0.5,0.8,0.5),(0.5,0.8,2.0),(0.5,0.4,0.5),(0.5,0.4,2.0),(1.5,0.4,1.0)]
out={}
for aH,gP,wP in pts:
    s=np.log((0.5,2,0.5,0.5,0.2,0.7,1.5,0.4,1e-6,1,1,1))
    f1=lambda x:V.E(np.concatenate([x,np.log([1e-6,1,1,1])]),aH,gP,wP,K2=False)
    r1=minimize(f1,s[:8],method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-10,maxiter=5000,maxfev=5000))
    x2=np.concatenate([r1.x,[r1.x[4],r1.x[5],r1.x[6],r1.x[7]]])
    f2=lambda x:V.E(x,aH,gP,wP)
    r2=minimize(f2,x2,method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-10,maxiter=7000,maxfev=7000))
    r2=minimize(f2,r2.x,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-11,maxiter=4000,maxfev=4000))
    E2,n1,n2=V.E(r2.x,aH,gP,wP,full=True)
    Eex,_=edP(6,8 if aH<1 else 10,np.sqrt(2*aH),gP,1.0,wP=wP)
    out[(aH,gP,wP)]=dict(ED=Eex,one=r1.fun,two=E2,n1=n1,n2=n2)
    print(aH,gP,wP,'ED',round(Eex+2,4),'one-bond',round(r1.fun+2,4),'two-bond',round(E2+2,4),'E1/E2 occ',round(n1,3),round(n2,3),flush=True)
    pickle.dump(out,open('mb.pkl','wb'))
