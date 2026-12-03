import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
import dressed
from tl import Wp
OUT=ROOT+'/../figs/'
b=np.load('bench4.npy',allow_pickle=True).item(); Ts=[0.5,1.0,2.0]
CHI={(0.25,1.0):1.2711,(1.0,1.0):0.9297,(2.0,1.0):0.5931}
fig,ax=plt.subplots(1,3,figsize=(7.6,2.6))
for k,a in enumerate([0.25,1.0,2.0]):
    r=b[(a,1.0)]
    ax[k].plot(r['tau'],r['Wex'],'k*',ms=5,label='exact')
    ax[k].plot(r['tau'],r['WB'],'-',color=C[0],label='variational closure')
    ax[k].set_xlabel(r'$\omega_0\tau$'); ax[k].set_title(rf'$\alpha_H={a:g}$, $k_BT=\hbar\omega_0$')
ax[0].set_ylabel(r'$W(\tau)$'); ax[0].legend(fontsize=7,loc='lower right')
plt.tight_layout(); plt.savefig(OUT+'closure_W.pdf')
fig,ax=plt.subplots(1,3,figsize=(7.6,2.8))
for k,a in enumerate([0.25,1.0,2.0]):
    mu=np.array([b[(a,T)]['muB'] for T in Ts]); inc=np.array([b[(a,T)]['muB_inc'] for T in Ts])
    ax[0].semilogy(Ts,mu,'o-',color=C[k],label=rf'$\alpha_H={a:g}$')
    ax[0].semilogy(Ts,np.maximum(inc,1e-3),':',color=C[k])
ax[0].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[0].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)'); ax[0].set_title('(a) mobility (dotted: hopping part)'); ax[0].legend(fontsize=6.5)
for k,a in enumerate([0.25,1.0,2.0]):
    r=dressed.solve(a,1.0,chi_target=CHI[(a,1.0)])
    ax[1].plot(Wp,r['resig'],color=C[k],label=rf'$\alpha_H={a:g}$')
ax[1].set_xlim(0,12); ax[1].set_yscale('log'); ax[1].set_ylim(1e-3,3); ax[1].set_xlabel(r'$\Omega/\omega_0$'); ax[1].set_ylabel(r'Re $\sigma(\Omega)$'); ax[1].set_title(r'(b) conductivity, $k_BT=\hbar\omega_0$'); ax[1].legend(fontsize=6.5)
keys=[(a,T) for a in [0.25,1.0,2.0] for T in Ts]; x=np.arange(9)
ax[2].bar(x,[100*b[k]['devB'] for k in keys],color=[C[0] if k[0]==0.25 else (C[1] if k[0]==1.0 else C[2]) for k in keys])
ax[2].set_xticks(x); ax[2].set_xticklabels([f'{T:g}' for a,T in keys],fontsize=7); ax[2].set_xlabel(r'$k_BT/\hbar\omega_0$ (grouped by $\alpha_H$)'); ax[2].set_ylabel(r'max $|W/W_{\rm exact}-1|$ (%)'); ax[2].set_title('(c) accuracy')
from matplotlib.patches import Patch
ax[2].legend(handles=[Patch(color=C[i],label=rf'$\alpha_H={a:g}$') for i,a in enumerate([0.25,1.0,2.0])],fontsize=6.5,loc='upper right')
plt.tight_layout(); plt.savefig(OUT+'closure_results.pdf'); print('ok')
