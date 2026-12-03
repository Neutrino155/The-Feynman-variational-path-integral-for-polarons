import numpy as np, sys, json
from rot import grids, Pi_of, D_of
def anderson(a,phi,D,g,m=6,iters=200,tol=3e-7,beta=0.5):
    r,dr,nu,dnu=g; X=[];F=[]
    x=np.concatenate([D.real,D.imag])
    for it in range(iters):
        Dc=x[:len(r)]+1j*x[len(r):]
        Dn=D_of(Pi_of(a,Dc,phi,r,dr,nu),phi,r,nu,dnu)
        fx=np.concatenate([Dn.real,Dn.imag])-x
        ch=np.abs(Dn/Dc-1).max()
        if not np.isfinite(ch): return None,it,ch
        if ch<tol: return Dn,it,ch
        X.append(x.copy());F.append(fx.copy()); X=X[-m:];F=F[-m:]
        if len(F)>1:
            dF=np.array([F[i+1]-F[i] for i in range(len(F)-1)]).T; dX=np.array([X[i+1]-X[i] for i in range(len(X)-1)]).T
            gam=np.linalg.lstsq(dF,fx,rcond=None)[0]
            x=x+beta*fx-(dX+beta*dF)@gam
        else: x=x+beta*fx
    return x[:len(r)]+1j*x[len(r):],it,ch
if __name__=='__main__':
    a=float(sys.argv[1]); start=sys.argv[2]; R=float(sys.argv[3]); nr=int(sys.argv[4]); phis=[float(p) for p in sys.argv[5:]]
    g=grids(R,nr=nr); r,dr,nu,dnu=g
    z=np.load(start); r0,D0=z['r'],z['D']; phi0=float(start.split('_')[-1][:-4])
    q=D0/(r0*np.exp(1j*phi0)); slope=q[-1]
    qi=np.interp(r,r0,q.real,right=slope.real)+1j*np.interp(r,r0,q.imag,right=slope.imag)
    for phi in phis:
        D=qi*r*np.exp(1j*phi)
        D2,it,ch=anderson(a,phi,D,g); print(f'phi {phi:.3f} iters {it} change {ch:.2e}',flush=True)
        if D2 is None: break
        qi=D2/(r*np.exp(1j*phi)); D=D2
        Pi=Pi_of(a,D,phi,r,dr,nu); m=1+Pi/(nu/np.exp(1j*phi))**2; sig=(1j/(nu*m)).real
        np.savez(f'D_{a}_{phi:.3f}.npz',r=r,D=D)
        json.dump(dict(a=a,phi=phi,nu=nu.tolist(),resig=sig.tolist()),open(f'rot_{a}_{phi:.3f}.json','w'))
        print('f-sum excl. Drude',(sig*dnu).sum()/(np.pi/2),flush=True)
