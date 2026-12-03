import numpy as np, sys, time
from pimc import run
G=512; lags=np.unique(np.concatenate([np.arange(1,9),np.round(np.geomspace(9,G//2,20)).astype(int)])).astype(np.int64)
a=float(sys.argv[1])
for T in [float(x) for x in sys.argv[2].split(',')]:
    beta=1/T; t0=time.time()
    W,Nk=run(1.0,2*a,beta,int(sys.argv[3]),2000,G,int(100*a+10*T),40,4000,lags)
    np.save(f'prod_{a}_{T}.npy',dict(W=W,N=Nk,tau=lags*beta/G,beta=beta),allow_pickle=True)
    print(a,T,'chi0',round(Nk.mean()/beta,4),'relerr(beta/2)',round(W.std(0)[-1]/np.sqrt(20)/W.mean(0)[-1],4),'t',round(time.time()-t0),flush=True)
