import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
r=pickle.load(open('wP.pkl','rb')); TT=[0.35,0.5,0.7,1.0,1.4,2.0]
fig,ax=plt.subplots(1,4,figsize=(7.4,2.3))
for k,(a,g) in enumerate([(0.25,0.4),(0.25,0.8),(1.0,0.4),(1.0,0.8)]):
    for j,w in enumerate([0.5,1.0,2.0]):
        ax[k].loglog(TT,[r[(a,g,w,T)]['mu'] for T in TT],'o-',ms=3,color=C[j],label=rf'$\omega_P={w:g}\,\omega_H$')
    ax[k].set_title(rf'({"abcd"[k]}) $\alpha_H={a:g}$, $g_P={g:g}$',fontsize=8); ax[k].set_xlabel(r'$k_BT/\hbar\omega_H$')
    ax[k].set_xticks([0.35,0.5,1,2]); ax[k].set_xticklabels(['0.35','0.5','1','2'])
    ax[k].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[k].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
for k,t in [(2,[0.3,0.5,1,2]),(3,[0.5,1,2])]:
    ax[k].set_yticks(t); ax[k].set_yticklabels([f'{x:g}' for x in t])
ax[0].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig('figs_wP.pdf'); print('ok')
