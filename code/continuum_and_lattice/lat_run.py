from lattice import *
import sys
n=int(sys.argv[1]); g=1.0
if n==3: QG[3]=None; del QG[3]
import lattice
if n==3:
    N=20; q=2*np.pi*(np.arange(N)+0.5)/N
    lattice.QG[3]=np.stack(np.meshgrid(q,q,q,indexing='ij'),-1).reshape(-1,3)
al=np.array([float(x) for x in sys.argv[2].split(",")])
rows=[]
for a in al:
    Jp,E1=solve_T1(a,g,n)
    best=None
    starts=[(1,1,1),(3,1,0.3),(10,0.3,0.01)] if n==3 else [(1,1,1),(3,1,0.3),(10,0.3,0.01),(3,0.3,1)]
    for lbf,lff,kf in starts:
        p0=np.log([max(Jp,1e-4),max(Jp,1e-4)*lbf,max(Jp,1e-4)*lff,kf])
        r=minimize(lambda p:E_mem(p,a,g,n),p0,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-11,maxiter=2500,maxfev=2500))
        if best is None or r.fun<best.fun: best=r
    J=1/g; g2=2*n*a/g
    pt=-g2*np.mean(1/(1+J*eg(n)))
    from scipy.special import expi
    sc=-g2-2*n*J**2*np.exp(-g2)*(expi(g2)-np.euler_gamma-np.log(g2))
    rows.append((a,E1+2*n,best.fun+2*n,pt,sc+2*n,Jp))
    print(np.round(rows[-1],4),np.round(np.exp(best.x),3),flush=True)
np.save(f"lat_n{n}_{sys.argv[3]}.npy",np.array(rows))
