import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from toy import disp
fig,ax=plt.subplots(1,1,figsize=(3.4,2.6))
for k,a in enumerate([0.5,1.5,2.5]):
    e=np.load(ROOT+f'/continuum_and_lattice/edK_{a}.npy'); K,Eed=e[:,0],e[:,1]
    Ks=np.linspace(0,np.pi,40); Eb,_=disp(a,Ks)
    ax.plot(Ks,Eb+2,'-',color=C[k],label=rf'$\alpha_H={a:g}$'); ax.plot(K,Eed,'*',color=C[k],ms=6)
ax.set_xlabel(r'$Ka$'); ax.set_ylabel(r'$E(K)+2J$ ($\hbar\omega_0$)'); ax.legend(fontsize=7,loc='center right'); ax.set_xlim(0,np.pi)
plt.tight_layout(); plt.savefig(ROOT+'/../figs/hol_disp.pdf'); print('ok')
