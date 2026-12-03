from fva import *
Ts=np.logspace(-1,1,14); out={}
for a in [1,3,5]:
    rows=[]; x0=solve0(a,(3.2+a/2,3))[:2]
    for T in Ts:
        b=1/T; v,w,_=solveT(a,b,x0); x0=(v,w)
        Om=np.array([0.02,0.04]); S=Sigma_direct(Om,v,w,b,[(a,1.0)],Tmax=max(400,40*b),dt=0.004)
        M=1-S.real/Om
        rows.append((T,v*v/w/w,M[0],M[1])); print(a,round(T,3),np.round(rows[-1],4),flush=True)
    out[a]=np.array(rows)
v,w,_=solve0(3,(4,3)); print('Feynman T=0 mass a=3',mass0(v,w,3))
np.save('thermmass.npy',out,allow_pickle=True)
