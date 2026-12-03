import numpy as np, itertools
def build(J,g2,T,gam,L):
    n=1/np.expm1(1/T)
    c=np.array([g2*(n+1),g2*n],complex); nu=np.array([gam+1j,gam-1j]); ct=np.array([c[1],c[0]])  # c-tilde
    K=4  # (bath m, exponent k): idx = 2*m+k
    ados=[t for t in itertools.product(range(L+1),repeat=K) if sum(t)<=L]
    index={a:i for i,a in enumerate(ados)}; N=len(ados)
    up=-np.ones((N,K),int); dn=-np.ones((N,K),int)
    for i,a in enumerate(ados):
        for j in range(K):
            b=list(a); b[j]+=1; b=tuple(b)
            if b in index: up[i,j]=index[b]
            if a[j]>0:
                b=list(a); b[j]-=1; dn[i,j]=index[tuple(b)]
    A=np.array(ados)
    damp=A@np.array([nu[0],nu[1],nu[0],nu[1]])
    H=np.array([[0,-J],[-J,0]],complex)
    V=[np.diag([1,0]).astype(complex),np.diag([0,1]).astype(complex)]
    return dict(N=N,up=up,dn=dn,A=A,damp=damp,H=H,V=V,c=c,ct=ct)
def rhs(R,S):
    H=S['H']; out=-1j*(H@R-R@H)-S['damp'][:,None,None]*R
    for j in range(4):
        m,k=divmod(j,2); V=S['V'][m]
        u=S['up'][:,j]; ok=u>=0
        Ru=np.zeros_like(R); Ru[ok]=R[u[ok]]
        out+=-1j*(V@Ru-Ru@V)
        d=S['dn'][:,j]; okd=d>=0
        Rd=np.zeros_like(R); Rd[okd]=R[d[okd]]
        nj=S['A'][:,j][:,None,None]
        out+=-1j*nj*(S['c'][k]*(V@Rd)-S['ct'][k]*(Rd@V))
    return out
def run(J,g2,T,gam,L,rho0,tmax,dt):
    S=build(J,g2,T,gam,L); R=np.zeros((S['N'],2,2),complex); R[0]=rho0
    ts=[0.0]; rs=[R[0].copy()]; t=0.0
    while t<tmax-1e-12:
        k1=rhs(R,S); k2=rhs(R+dt/2*k1,S); k3=rhs(R+dt/2*k2,S); k4=rhs(R+dt*k3,S)
        R=R+dt/6*(k1+2*k2+2*k3+k4); t+=dt; ts.append(t); rs.append(R[0].copy())
    return np.array(ts),np.array(rs),S['N']
if __name__=='__main__':
    g2,T,gam=2.0,1.0,0.1; n=1/np.expm1(1/T)
    ts,rs,N=run(0.0,g2,T,gam,10,np.array([[0.5,0.5],[0.5,0.5]],complex),6.0,0.01)
    v=np.linspace(0,6,6001); ReC=g2*(2*n+1)*np.cos(v)*np.exp(-gam*v)
    for tt in [1,2,4,6]:
        i=int(tt/0.01); vv=v[v<=tt]; ex=np.exp(-2*(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)((tt-vv)*ReC[:len(vv)],vv))
        print('t',tt,'HEOM |rho12|/0.5',abs(rs[i,0,1])/0.5,' exact',ex,'ADOs',N)
