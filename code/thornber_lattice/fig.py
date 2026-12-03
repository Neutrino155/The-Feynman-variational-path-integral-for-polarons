import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
OUT=ROOT+'/../figs/'
b=np.load('bench_0.25,1.0,2.0.npy',allow_pickle=True).item()
rA={}
for a in ['0.25','1.0','2.0']: rA.update(np.load(ROOT+f'/pimc/infer2_{a}.npy',allow_pickle=True).item())
fig,ax=plt.subplots(1,3,figsize=(7.6,2.8))
for k,(a,T) in enumerate([(0.25,1.0),(2.0,1.0)]):
    r=b[(a,T)]; tau=r['tau']
    ax[k].plot(tau,r['Wex'],'k*',ms=5,label='exact (path sampling)')
    ax[k].plot(tau,r['W'],'-',color=C[0],label=r'closure, variational $\chi_0$')
    ax[k].plot(tau,r['W']*r['chi0_ex']/r['chi0'],'--',color=C[1],label=r'closure, rescaled to exact $\chi_0$')
    ax[k].set_xlabel(r'$\omega_0\tau$'); ax[k].set_title(rf'({"ab"[k]}) $W(\tau)$, $\alpha_H={a:g}$, $k_BT=\hbar\omega_0$')
ax[0].set_ylabel(r'$W(\tau)$'); ax[0].legend(fontsize=6.5,loc='center right')
Ts=np.array([0.5,1.0,2.0])
for k,a in enumerate([0.25,1.0,2.0]):
    mu=[b[(a,T)]['mu'] for T in Ts]; sd=[b[(a,T)]['shape_dev'] for T in Ts]
    ok=np.array(sd)<0.07
    ax[2].semilogy(Ts,mu,'-',color=C[k],lw=1); ax[2].semilogy(Ts[ok],np.array(mu)[ok],'o',color=C[k],label=rf'$\alpha_H={a:g}$')
    ax[2].semilogy(Ts[~ok],np.array(mu)[~ok],'o',mfc='none',color=C[k])
    ax[2].semilogy(Ts,[rA[(a,T)]['prior'] for T in Ts],':',color=C[k],lw=1)
ax[2].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[2].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)'); ax[2].set_title('(c) self-consistent mobility')
ax[2].legend(fontsize=6.5,loc='upper right')
plt.tight_layout(); plt.savefig(OUT+'thornber_lattice.pdf'); print('ok')
