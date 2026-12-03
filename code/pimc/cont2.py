import numpy as np
from scipy.optimize import least_squares
w=np.linspace(1e-4,40,8000); dw=w[1]-w[0]
def K(tau,beta):
    t=tau[:,None]; x=w[None,:]
    num=1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta)
    return 2/np.pi*num/(1-np.exp(-x*beta))/x*dw
def resig(p,chi0):
    D=chi0/(1+np.exp(-p[0])); Gc=np.exp(p[1]); Wi=np.exp(p[2]); s=np.exp(p[3])
    drude=D*Gc/(w**2+Gc**2)
    g=np.exp(-(w-Wi)**2/(2*s*s)); g=g/(np.sum(g)*dw)
    inc=(chi0-D)*np.pi/2*g
    return drude+inc, D/Gc+inc[0]
def fit(W,Werr,tau,beta,chi0,starts=None):
    Km=K(tau,beta); best=None
    starts=starts or [[a,b,c,d] for a in [-2,0,2] for b in [np.log(0.1),np.log(1)] for c in [np.log(1),np.log(4)] for d in [np.log(1)]]
    for p0 in starts:
        r=least_squares(lambda p:(Km@resig(p,chi0)[0]-W)/Werr,p0,max_nfev=300)
        if best is None or r.cost<best.cost: best=r
    rs,mu=resig(best.x,chi0); return mu,rs,best
if __name__=='__main__':
    rng=np.random.default_rng(1)
    for beta,ptrue in [(2.0,[0.5,np.log(0.4),np.log(4),np.log(1.5)]),(1.0,[-1.0,np.log(1.0),np.log(6),np.log(2)])]:
        chi0=1.0; tau=np.linspace(0,beta,33)[1:-1]
        rs,mut=resig(ptrue,chi0); W=K(tau,beta)@rs
        for rel in [1e-3,3e-3,1e-2]:
            err=rel*W; mus=[]
            for rep in range(5):
                Wn=W+err*rng.standard_normal(len(W)); mu,_,_=fit(Wn,err,tau,beta,chi0); mus.append(mu)
            print('beta',beta,'noise',rel,'mu true',round(mut,3),'fit',round(np.mean(mus),3),'+-',round(np.std(mus),3))
