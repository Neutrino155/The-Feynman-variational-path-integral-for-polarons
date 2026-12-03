import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from tl import Wp, dO
OUT=ROOT+'/../figs/'
def ex_broad(e,W,eta):
    Om,wt,D=e['Om'],e['wt'],e['D']
    reg=np.array([np.sum(wt*eta/np.pi/((w-Om)**2+eta**2)) for w in W])
    return reg+np.pi*D*eta/np.pi/(W**2+eta**2)
def var_broad(res,W,eta):
    Wf=np.concatenate([-Wp[::-1],Wp]); rf=np.concatenate([res[::-1],res])
    return np.array([np.sum(rf*eta/np.pi/((w-Wf)**2+eta**2))*dO for w in W])
def ex_W(e,tau,beta):
    Om,wt,D=e['Om'],e['wt'],e['D']; m=Om>0; x=Om[m][None,:]; t=tau[:,None]
    num=1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta)
    return (2/np.pi*num/(1-np.exp(-x*beta))/x*wt[m][None,:]).sum(1)+D*tau*(1-tau/beta)
def var_W(res,tau,beta):
    t=tau[:,None]; x=Wp[None,:]; num=1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta)
    return (2/np.pi*num/(1-np.exp(-x*beta))/x*dO)@res
def compress(r):
    edges=np.arange(-40,40.0001,0.005); h,_=np.histogram(r['Om'],edges,weights=r['wt']); c=0.5*(edges[1:]+edges[:-1]); m=h!=0
    r=dict(r); r['Om']=c[m]; r['wt']=h[m]; return r
fig,ax=plt.subplots(2,4,figsize=(7.6,4.4)); W=np.linspace(0,12,300); eta=0.25
for i,a in enumerate([0.25,1.0]):
    d=np.load(f'ring_{a}_4.npy',allow_pickle=True).item()
    for j,T in enumerate([0.5,1.0]):
        r=compress(d[T]); beta=1/T
        ex=ex_broad(r,W,eta); va=var_broad(r['resig'],W,eta)
        A=ax[i,2*j]; A.semilogy(W,ex,'k-',lw=1.2,label='exact (ED)'); A.semilogy(W,va,'-',color=C[0],label='variational')
        A.set_ylim(1e-4,max(ex.max(),va.max())*1.5); A.set_title(rf'$\alpha_H={a:g}$, $k_BT={T:g}$',fontsize=8)
        if i==1: A.set_xlabel(r'$\Omega/\omega_0$')
        if j==0: A.set_ylabel(r'Re $\sigma_\eta(\Omega)$')
        tau=np.linspace(0,beta/2,40); B=ax[i,2*j+1]
        B.plot(tau,ex_W(r,tau,beta),'k*',ms=3,label='exact (ED)'); B.plot(tau,var_W(r['resig'],tau,beta),'-',color=C[0],label='variational')
        if i==1: B.set_xlabel(r'$\omega_0\tau$')
        B.set_title(r'$W(\tau)$',fontsize=8)
        for e2 in [0.25,0.5]:
            print(a,T,'eta',e2,'sigma_eta(0): exact',round(ex_broad(r,np.array([0.0]),e2)[0],4),'variational',round(var_broad(r['resig'],np.array([0.0]),e2)[0],4))
        tt=np.linspace(0.05,beta/2,20); print('   W max rel dev',round(np.max(np.abs(var_W(r['resig'],tt,beta)/ex_W(r,tt,beta)-1)),3),' Drude fraction exact',round(r['D']/r['chi_ex'],3))
ax[0,0].legend(fontsize=6.5)
plt.tight_layout(); plt.savefig(OUT+'ring_dynamics.pdf'); print('ok')
