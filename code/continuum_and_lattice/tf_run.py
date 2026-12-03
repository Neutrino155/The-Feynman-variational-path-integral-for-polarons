import numpy as np
from tf import E_of_V
from fva import solveT
V=np.concatenate([np.linspace(0.01,1,25),np.linspace(1.1,10,45)]); out={}
for a,b in [(1.0,1.0),(1.0,3.0),(3.0,1.0),(3.0,3.0)]:
    v,w,_=solveT(a,b,(4,3)); E=E_of_V(V,v,w,b,a,Tmax=300,dt=0.004); out[(a,b)]=E
    i=np.argmax(E); print(a,b,'Emax',E[i],'at V',V[i],flush=True)
np.save('tf.npy',dict(V=V,out=out),allow_pickle=True)
