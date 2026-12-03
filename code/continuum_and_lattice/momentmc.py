import numpy as np, sys, time
from fva import solveT, solve0
rng=np.random.default_rng(3)
def sample_moments(alpha,beta,dt=0.0625,nsamp=2000,batch=50):
    if beta>20: batch=8; nsamp=800; dt=0.125
    v,w,F=solveT(alpha,beta,(3.2+alpha/2,3))
    M=int(round(beta/dt)); M+=M%2; tau=np.arange(M)*beta/M; h=beta/M
    K=M//2; n=np.arange(1,K+1); wn=2*np.pi*n/beta
    A=wn**2*(wn**2+v**2)/(wn**2+w**2)
    E=np.exp(-1j*np.outer(wn,tau))           # K x M
    u=np.abs(tau[:,None]-tau[None,:]); u=np.minimum(u,beta-u)
    D=np.cosh(beta/2-u)/np.sinh(beta/2); Dw=np.cosh(w*(beta/2-u))/np.sinh(w*beta/2)
    C=w*(v*v-w*w)/4
    off=~np.eye(M,dtype=bool)
    vals=[]
    for b in range(nsamp//batch):
        z=(rng.standard_normal((batch,3,K))+1j*rng.standard_normal((batch,3,K)))*np.sqrt(1/(2*beta*A))
        x=2*np.real(np.einsum('bck,km->bcm',z,E))          # batch,3,M
        d2=np.zeros((batch,M,M))
        for c in range(3):
            dx=x[:,c,:,None]-x[:,c,None,:]; d2+=dx*dx
        r=np.sqrt(d2)
        Sint=-(alpha/(2*np.sqrt(2)))*h*h*np.sum(np.where(off,D/np.where(off,r,1.0),0.0),axis=(1,2))
        S0int=(C/2)*h*h*np.sum(Dw*d2,axis=(1,2))
        vals.append(S0int-Sint)
    X=np.concatenate(vals); X=X-X.mean()
    m2=np.mean(X**2); m3=np.mean(X**3)
    return v,w,F,m2,m3,len(X)
if __name__=='__main__':
    a=float(sys.argv[1]); out=[]
    for beta in [float(b) for b in sys.argv[2].split(',')]:
        t0=time.time(); v,w,F,m2,m3,N=sample_moments(a,beta)
        dB=-np.log(1+m2/2+m3/6)/beta; dK=-m2/(2*beta)
        out.append((beta,F,m2,m3,dB,dK)); print(a,beta,'mu2',round(m2,4),'mu3',round(m3,4),'bound shift',round(dB,5),'2nd cumulant shift',round(dK,5),'t',round(time.time()-t0),flush=True)
    np.save(f'moment_{a}.npy',np.array(out))
