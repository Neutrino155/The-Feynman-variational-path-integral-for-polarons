import numpy as np, sys, time
from ed import ed
a=float(sys.argv[1]); N=int(sys.argv[2]); M=int(sys.argv[3]); g=np.sqrt(2*a); out=[]
for m in range(N//2+1):
    K=2*np.pi*m/N; t0=time.time(); E,D=ed(N,M,g,1.0,k=K); out.append((K,E+2)); print(a,round(K,3),round(E+2,5),D,round(time.time()-t0),flush=True)
np.save(f'edK_{a}.npy',np.array(out))
