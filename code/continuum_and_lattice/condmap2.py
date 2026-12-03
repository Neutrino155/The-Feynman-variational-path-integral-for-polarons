import numpy as np, warnings, time; warnings.filterwarnings('ignore')
from fva import solveT, Sigma_direct
d=np.load('condmap.npy',allow_pickle=True).item(); al=d['al']; W=d['W']; R=d['R']; Gm=d['G']; beta=d['beta']
done=[i for i in range(len(al)) if R[i].any()]
start=max(done)+1; t0=time.time()
x0=solveT(al[start-1],beta,(4,3))[:2]
for i in range(start,len(al)):
    if time.time()-t0>240: break
    a=al[i]; v,w,_=solveT(a,beta,x0); x0=(v,w)
    S=Sigma_direct(W,v,w,beta,[(a,1.0)],Tmax=300,dt=0.005)
    Gm[i]=-S.imag; R[i]=-S.imag/((W-S.real)**2+S.imag**2)
    np.save('condmap.npy',dict(al=al,W=W,R=R,G=Gm,beta=beta),allow_pickle=True); print(i,a,R[i].min(),flush=True)
