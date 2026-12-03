# Optimal Gaussian (T=0) on rotated contours u=rho e^{i phi}, omega=nu e^{-i phi}; phi -> pi/2 gives real time/frequency
import numpy as np, sys, json
sqpi=np.sqrt(np.pi)
def grids(R,nr=2001,nn=6001):
    s=np.linspace(0,np.sqrt(R),nr)[1:]; r=s**2; dr=2*s*(s[1]-s[0])
    nu=np.exp(np.linspace(np.log(1e-4),np.log(1e5),nn)); dnu=nu*np.gradient(np.log(nu))
    return r,dr,nu,dnu
def Pi_of(a,D,phi,r,dr,nu):
    c=2*a/(3*sqpi); e=np.exp(1j*phi); u=r*e; om=nu/e
    Kr=c*np.exp(-u)*u**-1.5*((u/D)**1.5-1)
    P=c*sqpi*(np.sqrt(1-1j*om)+np.sqrt(1+1j*om)-2)
    tap=np.where(r<0.6*r[-1],1.0,0.5*(1+np.cos(np.pi*(r-0.6*r[-1])/(0.4*r[-1]))))
    g=Kr*dr*tap*e
    for k in range(0,len(nu),1000):
        P[k:k+1000]+=((1-np.cos(nu[k:k+1000,None]*r[None,:]))*g[None,:]).sum(1)
    return P
def D_of(Pi,phi,r,nu,dnu):
    e=np.exp(1j*phi)
    g=Pi/(nu**2*(nu**2/e**2+Pi))*dnu
    D=r*e+0j
    for k in range(0,len(r),500):
        D[k:k+500]-=(2/np.pi)*e*((1-np.cos(r[k:k+500,None]*nu[None,:]))*g[None,:]).sum(1)
    return D
def solve(a,phi,D,g,iters=300,mix=0.5,tol=3e-7):
    r,dr,nu,dnu=g
    for it in range(iters):
        Pi=Pi_of(a,D,phi,r,dr,nu); Dn=D_of(Pi,phi,r,nu,dnu)
        ch=np.abs(Dn/D-1).max(); D=mix*Dn+(1-mix)*D
        if not np.isfinite(ch): return None,None,it,ch
        if ch<tol: break
    return D,Pi_of(a,D,phi,r,dr,nu),it,ch
if __name__=='__main__':
    a=float(sys.argv[1]); phimax=float(sys.argv[2]); R=float(sys.argv[3])
    g=grids(R,nr=int(sys.argv[4]) if len(sys.argv)>4 else 2001); r,dr,nu,dnu=g
    D=r+0j; out={}; phiprev=0.0
    for phi in np.append(np.arange(0,phimax,0.1),phimax):
        D2,Pi,it,ch=solve(a,phi,D*np.exp(1j*(phi-phiprev)),g); phiprev=phi
        print(f'phi {phi:.3f} iters {it} change {ch:.2e}',flush=True)
        if D2 is None: break
        D=D2
    np.savez(f'D_{a}_{phi:.3f}.npz',r=r,D=D)
    m=1+Pi/(nu/np.exp(1j*phi))**2
    sig=(1j/(nu*m)).real
    print('f-sum (over pi/2):',(sig*dnu).sum()/(np.pi/2))
    json.dump(dict(a=a,phi=float(phi),nu=nu.tolist(),resig=sig.tolist(),mstar=float((1+Pi[0]/(nu[0]/np.exp(1j*phi))**2).real)),open(f'rot_{a}_{phi:.3f}.json','w'))
