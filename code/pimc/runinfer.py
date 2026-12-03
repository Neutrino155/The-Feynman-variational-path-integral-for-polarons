import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
from infer import prior_from_theory, fit_map, spectrum
rng=np.random.default_rng(7); res={}
for a in [0.25,1.0,2.0]:
    for T in [0.5,1.0,2.0]:
        d=np.load(f'prod_{a}_{T}.npy',allow_pickle=True).item(); W=d['W']; beta=d['beta']; tau=d['tau']; chi0=d['N'].mean()/beta
        th0,info=prior_from_theory(a,1.0,beta,chi0); mu_prior=spectrum(th0,chi0)[1]
        Wm=W.mean(0); We=W.std(0)/np.sqrt(len(W))
        th,mu_map=fit_map(Wm,We,tau,beta,chi0,th0)
        _,mu_free=fit_map(Wm,We,tau,beta,chi0,th0,use_prior=False)
        boots=[]
        for b in range(40):
            idx=rng.integers(0,len(W),len(W)); Wb=W[idx].mean(0)
            boots.append(fit_map(Wb,We,tau,beta,chi0,th0)[1])
        boots=np.array(boots)
        res[(a,T)]=dict(prior=mu_prior,post=mu_map,lo=np.percentile(boots,16),hi=np.percentile(boots,84),free=mu_free,fva=info['mu'],chi0=chi0,th=th,th0=th0)
        print(a,T,'prior',round(mu_prior,3),'(FVA memory fn',round(info['mu'],3),') posterior',round(mu_map,3),'[',round(np.percentile(boots,16),3),',',round(np.percentile(boots,84),3),'] data-only',round(mu_free,3),flush=True)
np.save('infer_results.npy',res,allow_pickle=True)
