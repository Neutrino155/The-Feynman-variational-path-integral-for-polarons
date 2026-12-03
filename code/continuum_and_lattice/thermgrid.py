import numpy as np, warnings; warnings.filterwarnings('ignore')
from fva import solveT, solve0
al=np.concatenate([np.linspace(0.25,12,24),np.linspace(13,28,8)]); Ts=np.logspace(np.log10(0.05),1,28)
out=np.full((len(al),len(Ts),3),np.nan)
for i,a in enumerate(al):
    x0=solve0(a,(3.2+a/2,3))[:2]
    for j,T in enumerate(Ts):
        try:
            v,w,F=solveT(a,1/T,x0); x0=(v,w); out[i,j]=(v,w,F)
        except Exception: pass
    print(i,a,flush=True)
    np.save('thermgrid.npy',dict(al=al,Ts=Ts,out=out),allow_pickle=True)
