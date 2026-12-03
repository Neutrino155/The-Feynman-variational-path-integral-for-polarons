import numpy as np
from scipy.optimize import minimize
from ed import exact_grand
def mf(beta,t,w0,g,mu):
    Fph=2*np.log(2*np.sinh(beta*w0/2))/beta
    def f(p):
        s,a=p; r=np.sqrt(g**2*a**2+t**2); e=np.array([g*s-mu-r,g*s-mu+r])
        return Fph+0.5*w0*(s*s+a*a)-2/beta*np.logaddexp(0,-beta*e).sum()
    best=min((minimize(f,x0,method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-13)) for x0 in [(-2*g,0.0),(-2*g,1.5*g),(-g,0.3)]),key=lambda r:r.fun)
    return best.fun,best.x
for beta in [4.0,10.0]:
    for g in [0.3,0.8,1.0,1.2,1.5]:
        mu=-2*g**2; ex,N=exact_grand(beta,1,1,g,mu); v,x=mf(beta,1,1,g,mu)
        print(f'beta={beta} g={g} exact={ex:.5f} MFbound={v:.5f} gap={v-ex:.5f} sbar,abar={np.round(x,3)}')
