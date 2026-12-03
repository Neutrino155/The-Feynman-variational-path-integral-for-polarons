import numpy as np, sys, time
from pimc import run
def fit_mass(W,beta,tmin):
    G=W.shape[1]; tau=np.arange(G)*beta/G; m=(tau>=tmin)&(tau<=beta-tmin)
    x=tau*(1-tau/beta); res=[]
    for w in W:
        A=np.column_stack([np.ones(m.sum()),x[m]]); c=np.linalg.lstsq(A,w[m],rcond=None)[0]; res.append(1/c[1])
    res=np.array(res); return res.mean(), res.std()/np.sqrt(len(res))
if __name__=="__main__":
  for a,beta,tmin in [(0.5,30.0,3.0),(1.5,40.0,4.0),(2.5,80.0,6.0)]:
        t0=time.time(); W,Nk=run(1.0,2*a,beta,30000,3000,64,11,60)
        m,e=fit_mass(W,beta,tmin)
        print('alpha',a,'beta',beta,'m*/m0',round(m*2,2),'+-',round(e*2,2),'<N>',round(Nk.mean(),1),'t',round(time.time()-t0),flush=True)
        np.save(f'W_{a}_{beta}.npy',W)
