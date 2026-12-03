import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
from scipy.signal import hilbert
from thorn_lat import gamma_thornber
import infer2
Om=infer2.Om; pos=infer2.pos
def run(a,T,nit=15000,seed=2):
    d=np.load(f'prod_{a}_{T}.npy',allow_pickle=True).item(); W=d['W']; beta=d['beta']; tau=d['tau']; chi0=d['N'].mean()/beta
    Wm=W.mean(0); We=W.std(0)/np.sqrt(len(W))
    Oc=np.linspace(0,14,141); Gc,Jp,gam=gamma_thornber(a,beta,Oc,chi0,Nk=500)
    Gf=np.interp(np.abs(Om),Oc,Gc); Gf=np.where(np.abs(Om)>14,Gc[-1]*(14/np.abs(Om))**3,Gf)
    t=tau[:,None]; x=Om[pos][None,:]; dO=Om[1]-Om[0]
    Km=2/np.pi*(1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta))/(1-np.exp(-x*beta))/x*dO
    def sig(th):
        c0,c1=th; G=np.exp(c0)*Gf*np.exp(c1*(np.abs(Om)-1))+1e-9
        ReS=np.imag(hilbert(G)); rs=chi0*G/((Om-ReS)**2+G**2); return rs, chi0/G[np.argmin(np.abs(Om))]
    def lp(th):
        rs,_=sig(th); m=Km@rs[pos]; return -0.5*np.sum(((m-Wm)/We)**2)-0.5*np.sum((th/np.array([1.0,0.5]))**2)
    rs0,mu0=sig(np.zeros(2)); chi2_0=np.mean(((Km@rs0[pos]-Wm)/We)**2)
    rng=np.random.default_rng(seed); th=np.zeros(2); l=lp(th); step=np.array([0.1,0.05]); ch=[]; acc=0; best=(l,th)
    for i in range(nit):
        p=th+step*rng.standard_normal(2); lq=lp(p)
        if np.log(rng.random())<lq-l: th,l=p,lq; acc+=1
        if l>best[0]: best=(l,th.copy())
        if i in (500,2000): step*=np.clip((acc/(i+1))/0.3,0.3,3)
        if i>3000 and i%10==0: ch.append(sig(th)[1])
    rsb,_=sig(best[1]); chi2_b=np.mean(((Km@rsb[pos]-Wm)/We)**2); ch=np.array(ch)
    return dict(prior=mu0,chi2_prior=chi2_0,med=np.median(ch),lo=np.percentile(ch,16),hi=np.percentile(ch,84),chi2_post=chi2_b,acc=acc/nit,chain=ch)
if __name__=='__main__':
    out={}
    for a in [float(x) for x in sys.argv[1].split(',')]:
        for T in [0.5,1.0,2.0]:
            r=run(a,T); out[(a,T)]=r
            print(a,T,'Thornber default mu',round(r['prior'],3),'chi2',round(r['chi2_prior'],1),'| posterior',round(r['med'],3),'[',round(r['lo'],3),round(r['hi'],3),'] chi2',round(r['chi2_post'],2),'acc',round(r['acc'],2),flush=True)
    np.save(f'infer3_{sys.argv[1]}.npy',out,allow_pickle=True)
