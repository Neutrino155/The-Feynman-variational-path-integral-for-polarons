import numpy as np, warnings, time; warnings.filterwarnings('ignore')
from fva import solveT, solve0
d=np.load('thermgrid.npy',allow_pickle=True).item(); al=d['al']; Ts=d['Ts']; out=d['out']
t0=time.time()
for i,a in enumerate(al):
    if np.isfinite(out[i]).all(): continue
    if time.time()-t0>250: break
    x0=solve0(a,(3.2+a/2,3))[:2]
    for j,T in enumerate(Ts):
        try: v,w,F=solveT(a,1/T,x0); x0=(v,w); out[i,j]=(v,w,F)
        except Exception: pass
    np.save('thermgrid.npy',dict(al=al,Ts=Ts,out=out),allow_pickle=True); print(i,a,round(time.time()-t0),flush=True)
print('remaining',sum(~np.isfinite(out[:,:,0]).all(1)))
