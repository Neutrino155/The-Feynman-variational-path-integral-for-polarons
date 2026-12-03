import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
rq=pickle.load(open('rubqp.pkl','rb')); rw=pickle.load(open('rub3d.pkl','rb'))
ub,uc=7.85,31.63   # e l^2/hbar in cm^2/Vs for l=b,c: convert back to natural units
mb=np.array([114.3,47.6,78.5,rw[('2D','A',300)][0]['mu'],rq[('2D',300)][0]['mu']])/ub
mc=np.array([58.1,41.3,40.9,rw[('2D','A',300)][1]['mu'],rq[('2D',300)][1]['mu']])/uc
labs=['golden\nrule$^*$','Gaussian\nwalk$^*$','quasi-\nparticle$^*$','Gaussian\nwalk','quasi-\nparticle']
fig,ax=plt.subplots(figsize=(3.4,2.4)); x=np.arange(5)
ax.bar(x-0.18,mb,0.36,color=C[0],label=r'$\mu_b$ ($eb^2/\hbar$)'); ax.bar(x+0.18,mc,0.36,color=C[1],label=r'$\mu_c$ ($ec^2/\hbar$)')
ax.axvline(2.5,color='gray',lw=0.6,ls=':')
for xi,(b,c) in enumerate(zip(mb,mc)): ax.text(xi,b+0.4,f'{b/c:.1f}',ha='center',fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=6); ax.set_ylabel(r'mobility'); ax.legend(fontsize=6.5); ax.set_ylim(0,max(mb)*1.18)
plt.tight_layout(); plt.savefig(ROOT+'/../figs/closures_2d.pdf')
print('ratios',np.round(mb/mc,2))
