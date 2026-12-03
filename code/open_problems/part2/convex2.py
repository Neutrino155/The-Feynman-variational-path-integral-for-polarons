from convex import *
import sys
for kind,L,pbc in [('1d',5,True),('1d',6,True),('2d',3,False)]:
    K=lattice(L,kind,pbc); N=K.shape[0]
    mn=0
    for trial in range(400):
        Lt=rng.integers(4,30); dt=rng.uniform(0.1,1.0); mu=rng.uniform(-3,3)
        x0=rng.normal(0,rng.uniform(0.3,4),(Lt,N)); d=rng.normal(0,1,(Lt,N)); h=1e-3
        f=[logdet(K,x0+k*h*d,dt,mu)[0] for k in (-1,0,1)]
        sec=(f[0]-2*f[1]+f[2])/h**2/(d**2).sum(); mn=min(mn,sec)
    print(kind,L,'pbc' if pbc else 'obc',mn,flush=True)
