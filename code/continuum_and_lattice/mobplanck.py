import numpy as np, warnings; warnings.filterwarnings('ignore')
from fva import solveT, solve0, mu_contour, Sigma_direct
Ts=np.logspace(-0.7,1.3,22); res={}
for a in [2.5,4.0,6.0]:
    x0=solve0(a,(3.2+a/2,3))[:2]; mus=[]
    for T in Ts:
        v,w,_=solveT(a,1/T,x0); x0=(v,w); mus.append(mu_contour(v,w,1/T,[(a,1.0)],X=max(200,8/T),dx=0.004))
    res[a]=np.array(mus); print(a,flush=True)
W=np.linspace(0.02,12,500); sw={}
for T in [0.5,1.0,2.0]:
    v,w,_=solveT(6.0,1/T,(10,1.5)); S=Sigma_direct(W,v,w,1/T,[(6.0,1.0)],Tmax=400,dt=0.004)
    sw[T]=-S.imag/((W-S.real)**2+S.imag**2); print('T',T,flush=True)
np.save('mobplanck.npy',dict(Ts=Ts,res=res,W=W,sw=sw),allow_pickle=True)
