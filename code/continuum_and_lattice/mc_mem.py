import numpy as np
from lattice import memgen, stat, cost
rng=np.random.default_rng(1)
def simulate(l0,lb,lf,kap,Ttot,dt):
    # 1D: states 0, 1(+), 2(-)
    t=0.0; X=0; s=0; times=np.arange(0,Ttot,dt); out=np.empty(len(times),int); k=0
    costacc=0.0
    while k<len(times):
        if s==0: rates=[('+',l0),('-',l0)]
        else:
            d=1 if s==1 else -1
            rates=[('back',lb),('fwd',lf),('relax',kap)]
        R=sum(r for _,r in rates); tau=rng.exponential(1/R)
        while k<len(times) and times[k]<t+tau: out[k]=X; k+=1
        t+=tau; u=rng.uniform(0,R); acc=0
        for name,r in rates:
            acc+=r
            if u<acc: break
        if s==0:
            X+= 1 if name=='+' else -1; s= 1 if name=='+' else 2
        else:
            d=1 if s==1 else -1
            if name=='back': X-=d; s=0
            elif name=='fwd': X+=d; s=s
            else: s=0
    return times,out
def p_analytic(u,l0,lb,lf,kap,Nq=2000):
    q=2*np.pi*(np.arange(Nq)+0.5)/Nq
    M=memgen(1,l0,lb,lf,kap,q[:,None]); pi=stat(memgen(1,l0,lb,lf,kap)[0].real)
    w,V=np.linalg.eig(M)                      # batch eig
    Vi=np.linalg.inv(V)
    c=np.einsum('i,qij->qj',pi,V)*np.einsum('qji,j->qj',Vi,np.ones(3)) if False else None
    res=[]
    for uu in u:
        E=np.einsum('qij,qj,qjk->qik',V,np.exp(uu*w),Vi)
        res.append(np.real(np.einsum('i,qij,j->q',pi,E,np.ones(3))).mean())
    return np.array(res)
if __name__=='__main__':
    p=(0.454,1.3419,0.5855,1.113); dt=0.05
    t,X=simulate(*p,Ttot=4e5,dt=dt)
    lags=np.arange(0,201,4); pe=[np.mean(X[l:]==X[:len(X)-l]) for l in lags]
    u=lags*dt; pa=p_analytic(u,*p)
    for i in range(0,len(u),5): print(round(u[i],2),round(pe[i],4),round(pa[i],4))
    np.save('mc_mem.npy',dict(u=u,pe=np.array(pe),pa=pa),allow_pickle=True)
