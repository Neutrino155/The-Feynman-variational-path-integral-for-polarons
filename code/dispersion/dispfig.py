import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from toy import disp
OUT=ROOT+'/../figs/'
f=np.load('frohK.npy',allow_pickle=True).item()
fig,ax=plt.subplots(1,3,figsize=(7.6,2.8))
for k,a in enumerate([1.0,3.0,5.0,7.0]):
    d=f[a]; ax[0].plot(d['k'],d['E']-d['E'][0],'o-',ms=3,color=C[k],label=rf'$\alpha={a:g}$')
    kk=np.linspace(0,1.2,50); ax[0].plot(kk,-kk**2/(2*d['MF']),':',color=C[k],lw=0.8)
ax[0].set_xlabel(r'$\kappa$ ($1/r_0$)'); ax[0].set_ylabel(r'$E(i\kappa)-E(0)$ ($\hbar\omega_0$)'); ax[0].set_title('(a) Fröhlich, imaginary momentum',fontsize=8); ax[0].legend(fontsize=6.5)
for k,a in enumerate([1.0,3.0,5.0]):
    d=f[a]; c=np.polyfit(d['k']**2,d['E'],2); K=np.linspace(0,1.2,100)
    EK=np.polyval(c,-K**2)-c[-1]; EK=np.where(np.cumsum(EK>=1.0)>0,1.0,EK)
    ax[1].plot(K,EK,color=C[k],label=rf'$\alpha={a:g}$'); ax[1].plot(K,K**2/(2*d['MF']),':',color=C[k],lw=0.8)
ax[1].axhline(1,color='gray',lw=0.6,ls='--'); ax[1].set_ylim(0,1.1)
ax[1].set_xlabel(r'$K$ ($1/r_0$)'); ax[1].set_ylabel(r'$E(K)-E(0)$'); ax[1].set_title('(b) Fröhlich, real $K$',fontsize=8); ax[1].legend(fontsize=6.5)
for k,a in enumerate([0.5,1.5,2.5]):
    e=np.load(ROOT+f'/continuum_and_lattice/edK_{a}.npy'); K,Eed=e[:,0],e[:,1]
    Ks=np.linspace(0,np.pi,30); Eb,_=disp(a,Ks)
    ax[2].plot(Ks,Eb+2,'-',color=C[k],label=rf'$\alpha_H={a:g}$'); ax[2].plot(K,Eed,'*',color=C[k],ms=6)
ax[2].set_xlabel(r'$Ka$'); ax[2].set_ylabel(r'$E(K)+2J$'); ax[2].set_title('(c) Holstein 1D (stars: exact)',fontsize=8); ax[2].legend(fontsize=6.5,loc='center right')
plt.tight_layout(); plt.savefig(OUT+'dispersions.pdf'); print('ok')
