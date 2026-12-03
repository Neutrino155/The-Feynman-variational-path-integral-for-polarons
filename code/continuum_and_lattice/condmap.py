import numpy as np, warnings; warnings.filterwarnings('ignore')
from fva import solveT, solve0, Sigma_direct
beta=3.0; al=np.linspace(0.5,8,31); W=np.linspace(0.02,25,700); R=np.zeros((len(al),len(W))); Gm=np.zeros_like(R)
x0=(3.3,3)
for i,a in enumerate(al):
    v,w,_=solveT(a,beta,x0); x0=(v,w)
    S=Sigma_direct(W,v,w,beta,[(a,1.0)],Tmax=400,dt=0.004)
    Gm[i]=-S.imag; R[i]=-S.imag/((W-S.real)**2+S.imag**2)
    print(i,a,R[i].min(),flush=True)
    np.save('condmap.npy',dict(al=al,W=W,R=R,G=Gm,beta=beta),allow_pickle=True)
