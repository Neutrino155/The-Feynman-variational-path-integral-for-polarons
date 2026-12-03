import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
OUT=ROOT+'/../figs/'
b=np.load('bench4.npy',allow_pickle=True).item(); Ts=[0.5,1.0,2.0]
best=lambda a,T: ('A' if a<0.5 else 'B')
fig,ax=plt.subplots(1,3,figsize=(7.6,2.8))
r=b[(2.0,0.5)]; ax[0].plot(r['tau'],r['Wex'],'k*',ms=5,label='exact'); ax[0].plot(r['tau'],r['WB'],'-',color=C[0],label='dressed + memory $\\chi_0$'); ax[0].plot(r['tau'],r['WA'],'--',color=C[1],label='undressed')
ax[0].set_ylim(0,0.25); ax[0].set_xlabel(r'$\omega_0\tau$'); ax[0].set_ylabel(r'$W(\tau)$'); ax[0].set_title(r'(a) $\alpha_H=2$, $k_BT=0.5\hbar\omega_0$'); ax[0].legend(fontsize=6.5,loc='center right')
for k,a in enumerate([0.25,1.0,2.0]):
    mu=[b[(a,T)]['muA' if best(a,T)=='A' else 'muB'] for T in Ts]
    ax[1].semilogy(Ts,mu,'o-',color=C[k],label=rf'$\alpha_H={a:g}$')
ax[1].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[1].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)'); ax[1].set_title('(b) mobility, variationally selected closure'); ax[1].legend(fontsize=6.5)
keys=[(a,T) for a in [0.25,1.0,2.0] for T in Ts]; x=np.arange(9)
ax[2].bar(x,[b[k]['devA' if best(*k)=='A' else 'devB'] for k in keys],color=[C[0] if best(*k)=='B' else C[2] for k in keys])
ax[2].set_xticks(x); ax[2].set_xticklabels([f'{a:g},{T:g}' for a,T in keys],rotation=60,fontsize=6); ax[2].set_ylabel(r'max $|W/W_{\rm exact}-1|$'); ax[2].set_title(r'(c) deviation, ($\alpha_H$, $k_BT$)')
plt.tight_layout(); plt.savefig(OUT+'memory_closure.pdf'); print('ok')
