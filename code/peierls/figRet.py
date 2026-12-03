import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
r=pickle.load(open('retgrid.pkl','rb')); TT=[0.25,0.35,0.5,0.7,1.0,1.4,2.0,3.0]
fig,ax=plt.subplots(1,2,figsize=(6.8,2.6))
for j,a in enumerate([0.25,0.5,0.75,1.0,1.5]):
    ax[0].loglog(TT,[r[(a,T)]['mu_gb'] for T in TT],'--',color=C[j],lw=1)
    ax[0].loglog(TT,[r[(a,T)]['mu_ret'] for T in TT],'o-',ms=3,color=C[j],label=rf'$\alpha_H={a:g}$')
    ax[1].plot(TT,[r[(a,T)]['f_gb']/r[(a,T)]['g'] for T in TT],'--',color=C[j],lw=1)
    ax[1].plot(TT,[r[(a,T)]['f_ret']/r[(a,T)]['g'] for T in TT],'o-',ms=3,color=C[j],label=rf'$\alpha_H={a:g}$')
for k in (0,1):
    ax[k].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[k].set_xscale('log')
    ax[k].set_xticks([0.25,0.5,1,2,3]); ax[k].set_xticklabels(['0.25','0.5','1','2','3']); ax[k].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[0].legend(fontsize=6); ax[0].set_title('(a) mobility: retarded (solid), static (dashed)',fontsize=8)
ax[1].set_ylabel(r'$f/g$'); ax[1].set_ylim(0,1.05); ax[1].set_title('(b) dressing fraction',fontsize=8)
plt.tight_layout(); plt.savefig('figs_ret.pdf'); print('ok')
