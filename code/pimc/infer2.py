import numpy as np, warnings, sys; warnings.filterwarnings('ignore')
from scipy.signal import hilbert
from gfva import gamma_fva, gamma_from_C
from infer import K as Kmat, w as wpos
Om=np.linspace(-40,40,2**13+1)[:-1]; pos=Om>0
def build(a,beta,chi0):
    Oc=np.linspace(-20,20,801); C,Jp,_=gamma_fva(a,1.0,beta,Oc)
    Cf=np.interp(Om,Oc,C,left=0,right=0); Gf=gamma_from_C(Cf,Om,beta,chi0)
    g2=2*a; Ts=0.5/np.tanh(beta/2); s=max(0.3,2*np.sqrt(g2*Ts))
    return Gf,s,Jp
def sigma(th,Gf,s,chi0):
    c0,c1,lnA,Oi=th
    G=np.exp(c0)*Gf*np.exp(c1*(np.abs(Om)-1))+np.exp(lnA)*(np.exp(-(Om-Oi)**2/(2*s*s))+np.exp(-(Om+Oi)**2/(2*s*s)))+1e-9
    ReS=np.imag(hilbert(G)); rs=chi0*G/((Om-ReS)**2+G**2)
    return rs, chi0/G[np.argmin(np.abs(Om))]
def run_case(a,T,nit=20000,seed=1):
    d=np.load(f'prod_{a}_{T}.npy',allow_pickle=True).item(); W=d['W']; beta=d['beta']; tau=d['tau']; chi0=d['N'].mean()/beta
    Wm=W.mean(0); We=W.std(0)/np.sqrt(len(W))
    Gf,s,Jp=build(a,beta,chi0)
    t=tau[:,None]; x=Om[pos][None,:]; dO=Om[1]-Om[0]
    Km=2/np.pi*(1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta))/(1-np.exp(-x*beta))/x*dO
    g2=2*a; th0=np.array([0.0,0.0,np.log(0.1*g2),max(1.0,2*g2)]); sig=np.array([1.0,0.5,2.0,0.5*max(1.0,2*g2)])
    def logp(th):
        rs,_=sigma(th,Gf,s,chi0); m=Km@rs[pos]
        return -0.5*np.sum(((m-Wm)/We)**2)-0.5*np.sum(((th-th0)/sig)**2), m
    rng=np.random.default_rng(seed)
    lp0,m0=logp(th0); chi2_prior=np.mean(((m0-Wm)/We)**2)
    th=th0.copy(); lp=lp0; step=0.1*sig; chain=[]; acc=0; best=(lp,th.copy())
    for it in range(nit):
        prop=th+step*rng.standard_normal(4); lq,_=logp(prop)
        if np.log(rng.random())<lq-lp: th,lp=prop,lq; acc+=1
        if lp>best[0]: best=(lp,th.copy())
        if it in (1000,3000): step*=np.clip((acc/(it+1))/0.25,0.3,3)
        if it>5000 and it%10==0: chain.append(sigma(th,Gf,s,chi0)[1])
    c=np.array(chain); mu_prior=sigma(th0,Gf,s,chi0)[1]
    rsb,_=sigma(best[1],Gf,s,chi0); chi2_post=np.mean(((Km@rsb[pos]-Wm)/We)**2)
    return dict(prior=mu_prior,med=np.median(c),lo=np.percentile(c,16),hi=np.percentile(c,84),lo95=np.percentile(c,2.5),hi95=np.percentile(c,97.5),chi2_prior=chi2_prior,chi2_post=chi2_post,acc=acc/nit,chi0=chi0,best=best[1],chain=c)
if __name__=='__main__':
    out={}
    for a in [float(x) for x in sys.argv[1].split(',')]:
        for T in [0.5,1.0,2.0]:
            r=run_case(a,T); out[(a,T)]=r
            print(a,T,'prior',round(r['prior'],3),'post',round(r['med'],3),'[',round(r['lo'],3),round(r['hi'],3),'] chi2 prior',round(r['chi2_prior'],1),'post',round(r['chi2_post'],2),'acc',round(r['acc'],2),flush=True)
    np.save(f'infer2_{sys.argv[1]}.npy',out,allow_pickle=True)
