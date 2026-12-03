from lattice import *
ed=np.load('ed1d.npy'); g=1.0; n=1; rows=[]; prev=None
for a in ed[:,0]:
    Jp,E1=solve_T1(a,g,n)
    best=None
    starts=[(1,1,1),(3,1,0.3),(10,0.3,0.01),(3,0.3,1)]
    p0s=[np.log([max(Jp,1e-4),max(Jp,1e-4)*b,max(Jp,1e-4)*f,k]) for b,f,k in starts]
    if prev is not None: p0s.append(prev)
    for p0 in p0s:
        r=minimize(lambda p:E_mem(p,a,g,n),p0,method='Nelder-Mead',options=dict(xatol=1e-8,fatol=1e-12,maxiter=3000,maxfev=3000))
        if best is None or r.fun<best.fun: best=r
    prev=best.x
    rows.append([a,E1+2,best.fun+2,Jp]+list(np.exp(best.x))); print(np.round(rows[-1],5),flush=True)
np.save('memscan1d.npy',np.array(rows))
