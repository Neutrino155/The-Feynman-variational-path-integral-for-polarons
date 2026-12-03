import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from heom import run
from heomrate import niba_damped
OUT=ROOT+'/../figs/'
Js=np.array([0.2,0.5,1.0,1.5]); Wh=np.array([0.014297,0.085465,0.152464,0.106361])
JJ=np.logspace(np.log10(0.1),np.log10(2),30); Wn=np.array([niba_damped(J,2.0,1.0,0.1) for J in JJ])
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
ax[0].loglog(JJ,Wn,'-',color=C[0],label='NIBA'); ax[0].loglog(Js,Wh,'k*',ms=8,label='HEOM (numerically exact)')
ax[0].set_xlabel(r'$J/\hbar\omega_0$'); ax[0].set_ylabel(r'hopping rate $W$ ($\omega_0$)'); ax[0].set_title(r'(a) dimer rate, $E_p=2\hbar\omega_0$, $k_BT=\hbar\omega_0$'); ax[0].legend(fontsize=7)
for k,J in enumerate([0.5,1.0]):
    ts,rs,N=run(J,2.0,1.0,0.1,14,np.array([[1,0],[0,0]],complex),12.0,0.01)
    ax[1].plot(ts,np.real(rs[:,0,0]),color=C[k],label=rf'HEOM, $J={J:g}$')
    W=niba_damped(J,2.0,1.0,0.1); ax[1].plot(ts,0.5+0.5*np.exp(-2*W*ts),'--',color=C[k],label=rf'NIBA rate, $J={J:g}$')
ax[1].set_xlabel(r'$\omega_0 t$'); ax[1].set_ylabel(r'$P_1(t)$'); ax[1].set_title('(b) population of the initial site'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT+'heom_dimer.pdf'); print('ok')
