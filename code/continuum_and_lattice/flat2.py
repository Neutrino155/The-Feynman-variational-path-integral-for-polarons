import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np
from style import *
from lat_mu import *
OUT=ROOT+'/../figs/'
Ts=np.logspace(-0.8,0.8,18); g=1.0
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
for i,a in enumerate([0.25,0.5,1.0]):
    mus=[];jps=[];mu0=[]
    for T in Ts:
        Jp,F=solveF_T1(a,g,1/T); mus.append(mu_T1(Jp,a,g,1/T)[0]); jps.append(Jp); mu0.append(mu_T1(1.0,a,g,1/T)[0])
    ax[0].plot(Ts,mus,'o-',ms=3,color=C[i],label=fr'$\alpha_H={a}$'); ax[0].plot(Ts,mu0,':',color=C[i])
    ax[1].plot(Ts,jps,'o-',ms=3,color=C[i],label=fr'$\alpha_H={a}$')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[0].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[0].legend(); ax[0].set_title('(a) DC mobility, 1D, $\\gamma=1$',fontsize=9)
ax[1].set_xscale('log'); ax[1].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[1].set_ylabel(r"$J'/J$"); ax[1].legend(); ax[1].set_title('(b) optimal renormalised hopping',fontsize=9)
from matplotlib.ticker import FixedLocator,NullFormatter,NullLocator
for a_ in ax:
    a_.xaxis.set_major_locator(FixedLocator([0.2,0.5,1,2,5])); a_.xaxis.set_minor_locator(NullLocator()); a_.set_xticklabels(['0.2','0.5','1','2','5'])
plt.tight_layout(); plt.savefig(OUT+'lat_mobility.pdf'); print('ok')
