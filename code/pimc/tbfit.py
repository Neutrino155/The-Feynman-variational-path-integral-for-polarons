import numpy as np
from scipy.special import ive
from scipy.optimize import least_squares
def bridge_tb(tau,beta,ts):
    x=np.arange(-80,81)[:,None]
    num=np.sum(x**2*ive(x,2*ts*tau)*ive(x,2*ts*(beta-tau)),axis=0); den=ive(0,2*ts*beta)
    return num/den
def fit_tb(W,beta,tmin):
    G=W.shape[1]; tau=np.arange(G)*beta/G; m=(tau>=tmin)&(tau<=beta-tmin)
    res=[]
    for w in W:
        f=lambda p: (p[0]+bridge_tb(tau[m],beta,np.exp(p[1]))-w[m])
        r=least_squares(f,[w[m].min(),np.log(0.1)]); res.append(1/np.exp(r.x[1]))
    res=np.array(res); return res.mean(),res.std()/np.sqrt(len(res))
if __name__=='__main__':
    for a,beta,tmin in [(0.5,30.0,3.0),(1.5,40.0,4.0),(2.5,80.0,6.0)]:
        W=np.load(f'W_{a}_{beta}.npy'); m,e=fit_tb(W,beta,tmin)
        print('alpha',a,'m*/m0 (tight-binding bridge fit)',round(m,2),'+-',round(e,2))
