import numpy as np; from scipy.linalg import expm
rng=np.random.default_rng(3); worst=-1e9
for trial in range(200):
    n=rng.integers(2,7); V=rng.normal(0,1.5,n); pi=np.exp(-V); pi/=pi.sum()
    L0=np.zeros((n,n)); A=np.zeros((n,n)); seen=set()
    for a in range(n):
        for b in range(n):
            for d in (-2,-1,0,1,2):
                if (a,b,d) in seen or (a==b and d==0): continue
                lam=rng.exponential()*(rng.random()<0.5)
                for (x,y,dd) in [(a,b,d),(b,a,-d)]:
                    if (x,y,dd) in seen and (x,y,dd)!=(a,b,d): continue
                    seen.add((x,y,dd)); r=lam*np.exp(-(V[y]-V[x])/2)
                    L0[y,x]+=r; L0[x,x]-=r; A[y,x]+=r*dd
                    if (x,y,dd)==(b,a,-d): break
    # drift-free check and velocity autocorrelation C(s)=1^T A e^{s L0} A pi
    for s in np.linspace(0.01,5,8):
        C=np.ones(n)@A@expm(s*L0)@A@pi
        worst=max(worst,C/ (np.abs(A).sum()**2+1e-12))
print('max normalised velocity autocorrelation (should be <=0):',worst)
