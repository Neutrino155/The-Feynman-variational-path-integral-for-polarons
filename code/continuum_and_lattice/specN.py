import numpy as np, warnings; warnings.filterwarnings('ignore')
from fva import tgrid, solve0, solveT, mu_contour, Sigma_direct
def GN_real(t,w,v,beta):
    w=np.asarray(w); v=np.asarray(v); N=len(w)
    a0=np.prod(w**2/v**2)
    b=np.array([np.prod(v[p]**2-w**2)/(v[p]**2*np.prod([v[p]**2-v[q]**2 for q in range(N) if q!=p])) for p in range(N)])
    it=1j*t; G=a0*it*(1-it/beta)
    for p in range(N):
        G=G+b[p]/v[p]*(np.cosh(v[p]*beta/2)-np.cosh(v[p]*(beta/2-it)))/np.sinh(v[p]*beta/2)
    return G
def Sigma_G(W,G,t,wt,beta,alpha):
    lg=np.log(np.abs(G))+1j*np.unwrap(np.angle(G))
    S=2*alpha/(3*np.sqrt(np.pi))*np.cosh(beta/2-1j*t)/np.sinh(beta/2)*np.exp(-1.5*lg)
    ImS=S.imag*wt
    return np.array([np.sum((np.exp(1j*O*t)-1)*ImS)/O for O in W])
if __name__=='__main__':
    m=np.load('multiN.npy'); beta=10.0; t,wt=tgrid(400,0.005); W=np.linspace(0.05,30,700); out={}
    for a in [3.0,5.0,7.0]:
        row=m[m[:,0]==a][0]; w2=[row[3],row[4]]; v2=[row[5],row[6]]; v1,w1=row[7],row[8]
        for N,(ww,vv) in [(1,([w1],[v1])),(2,(w2,v2))]:
            G=GN_real(t,ww,vv,beta); S=Sigma_G(W,G,t,wt,beta,a)
            out[(a,N)]=S; print(a,N,flush=True)
    np.save('specN.npy',dict(W=W,out=out),allow_pickle=True)
