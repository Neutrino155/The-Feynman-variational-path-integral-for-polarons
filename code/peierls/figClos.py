import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
rq=pickle.load(open('rubqp.pkl','rb')); rw=pickle.load(open('rub3d.pkl','rb'))
labs=['golden\nrule$^*$','Gaussian\nwalk$^*$','quasi-\nparticle$^*$','Gaussian\nwalk','quasi-\nparticle']
mb=[114.3,47.6,78.5,rw[('2D','A',300)][0]['mu'],rq[('2D',300)][0]['mu']]; mc=[58.1,41.3,40.9,rw[('2D','A',300)][1]['mu'],rq[('2D',300)][1]['mu']]
fig,ax=plt.subplots(figsize=(3.4,2.4)); x=np.arange(5)
ax.bar(x-0.18,mb,0.36,color=C[0],label=r'$\mu_b$'); ax.bar(x+0.18,mc,0.36,color=C[1],label=r'$\mu_c$')
ax.axvline(2.5,color='gray',lw=0.6,ls=':')
ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=6); ax.set_ylabel(r'$\mu$ at 300 K (cm$^2$/Vs)'); ax.legend(fontsize=7)
for xi,(b,c) in enumerate(zip(mb,mc)): ax.text(xi,max(b,c)+3,f'{b/c:.2f}',ha='center',fontsize=6)
plt.tight_layout(); plt.savefig(ROOT+'/../figs/closures_2d.pdf'); print('ok')
