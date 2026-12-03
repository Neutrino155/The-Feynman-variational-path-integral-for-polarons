import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
OUT=ROOT+'/../figs/'
b=np.load('bench_dressed.npy',allow_pickle=True).item(); u=np.load('bench_0.25,1.0,2.0.npy',allow_pickle=True).item()
fig,ax=plt.subplots(1,3,figsize=(7.6,2.8))
r=b[(2.0,1.0)]; tau=r['tau']
ax[0].plot(tau,r['Wex'],'k*',ms=5,label='exact (path sampling)')
ax[0].plot(tau,r['W'],'-',color=C[0],label='dressed closure')
ax[0].plot(tau,u[(2.0,1.0)]['W'],'--',color=C[1],label='undressed closure')
ax[0].set_xlabel(r'$\omega_0\tau$'); ax[0].set_ylabel(r'$W(\tau)$'); ax[0].set_title(r'(a) $\alpha_H=2$, $k_BT=\hbar\omega_0$'); ax[0].legend(fontsize=6.5,loc='lower right')
Ts=np.array([0.5,1.0,2.0])
for k,a in enumerate([0.25,1.0,2.0]):
    ax[1].semilogy(Ts,[b[(a,T)]['mu'] for T in Ts],'o-',color=C[k],label=rf'$\alpha_H={a:g}$')
    ax[1].semilogy(Ts,[max(b[(a,T)]['mu_inc'],1e-4) for T in Ts],':',color=C[k])
ax[1].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[1].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)'); ax[1].set_title('(b) mobility (dotted: incoherent part)'); ax[1].legend(fontsize=6.5)
x=np.arange(9); lab=[f'{a:g},{T:g}' for a in [0.25,1.0,2.0] for T in Ts]
ax[2].bar(x-0.2,[np.max(np.abs(u[(a,T)]['W']/u[(a,T)]['Wex']-1)) for a in [0.25,1.0,2.0] for T in Ts],0.4,color=C[1],label='undressed')
ax[2].bar(x+0.2,[b[(a,T)]['raw'] for a in [0.25,1.0,2.0] for T in Ts],0.4,color=C[0],label='dressed')
ax[2].set_xticks(x); ax[2].set_xticklabels(lab,rotation=60,fontsize=6); ax[2].set_ylabel(r'max $|W/W_{\rm exact}-1|$'); ax[2].set_title(r'(c) deviation, ($\alpha_H$, $k_BT$)'); ax[2].legend(fontsize=6.5)
plt.tight_layout(); plt.savefig(OUT+'dressed_closure.pdf'); print('ok')
