import numpy as np, warnings; warnings.filterwarnings('ignore')
from infer import K, spectrum
r=np.load('infer_results.npy',allow_pickle=True).item(); rng=np.random.default_rng(11); out={}
for key in sorted(r):
    a,T=key; d=np.load(f'prod_{a}_{T}.npy',allow_pickle=True).item(); W=d['W']; beta=d['beta']; tau=d['tau']; chi0=r[key]['chi0']
    Wm=W.mean(0); We=W.std(0)/np.sqrt(len(W)); Km=K(tau,beta); th0=r[key]['th0']
    sig=np.array([1.0,1.0,0.5*max(th0[2],1.0),0.5])
    def logp(th):
        m=Km@spectrum(th,chi0)[0]
        if not np.all(np.isfinite(m)): return -np.inf
        return -0.5*np.sum(((m-Wm)/We)**2)-0.5*np.sum(((th-th0)/sig)**2)
    th=r[key]['th'].copy(); lp=logp(th); step=0.05*sig; chain=[]; acc=0
    for it in range(30000):
        prop=th+step*rng.standard_normal(4); lq=logp(prop)
        if np.log(rng.random())<lq-lp: th,lp=prop,lq; acc+=1
        if it>5000 and it%10==0: chain.append(spectrum(th,chi0)[1])
        if it==2000:
            rate=acc/2000; step*=np.clip(rate/0.25,0.3,3)
    c=np.array(chain); out[key]=c
    print(key,'post median',round(np.median(c),3),'68% [',round(np.percentile(c,16),3),',',round(np.percentile(c,84),3),'] 95% [',round(np.percentile(c,2.5),3),',',round(np.percentile(c,97.5),3),'] prior',round(r[key]['prior'],3),'acc',round(acc/30000,2),flush=True)
np.save('mcmc_results.npy',out,allow_pickle=True)
