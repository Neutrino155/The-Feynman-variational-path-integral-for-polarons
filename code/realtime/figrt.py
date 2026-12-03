import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice'); sys.path.insert(0,ROOT+'/heom')
from style import *
from rtmc import run
from heom import run as heom_run
OUT=ROOT+'/../figs/'
ts,rs,_=heom_run(0.5,2.0,1.0,0.1,14,np.array([[1,0],[0,0]],complex),6.0,0.01)
tg,P,err,tr,sgn=run(0.5,2.0,1.0,0.1,0.5,N=40000,nb=10,seed=3)
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
ax[0].plot(ts,rs[:,0,0].real,'k-',label='HEOM (exact)')
ax[0].fill_between(tg,P-2*err,P+2*err,color=C[0],alpha=0.3,lw=0); ax[0].plot(tg,P,color=C[0],label='real-time path sampling')
ax[0].set_xlabel(r'$\omega_0t$'); ax[0].set_ylabel('$P_1(t)$'); ax[0].set_title(r'(a) dimer, $J=0.5$, $E_p=2$, $k_BT=1$'); ax[0].legend(fontsize=7)
for k,g2 in enumerate([0.5,1.0,2.0,4.0]):
    tg2,_,_,_,s2=run(0.5,g2,1.0,0.1,0.5,N=30000,nb=4,seed=k)
    m=s2>1e-3; ax[1].semilogy(tg2[m],s2[m],color=C[k],label=rf'$g^2={g2:g}$')
ax[1].set_xlabel(r'$\omega_0t$'); ax[1].set_ylabel('average sign'); ax[1].set_title('(b) phase problem'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT+'realtime.pdf'); print('ok')
