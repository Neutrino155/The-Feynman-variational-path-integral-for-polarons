import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np
from style import *
from manypol import mobility
OUT=ROOT+'/../figs/'
a=0.1; eta=0.3; U=np.sqrt(2)*a/(1-eta)
ns=np.logspace(-4,1.3,22)
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
for k,beta in enumerate([1.0,3.0,10.0]):
    m0=mobility(1e-7,beta,a)[0]
    r=[mobility(n,beta,a)[0]/m0 for n in ns]; rs=[mobility(n,beta,a,screen=U)[0]/m0 for n in ns]
    ax[0].semilogx(ns,r,color=C[k],label=rf'$k_BT={1/beta:.2g}\hbar\omega_0$')
    ax[1].semilogx(ns,rs,color=C[k],label=rf'$k_BT={1/beta:.2g}\hbar\omega_0$')
    lam3=(2*np.pi*beta)**1.5; ax[0].axvline(2/lam3,color=C[k],ls=':',lw=0.8); ax[1].axvline(2/lam3,color=C[k],ls=':',lw=0.8)
for a_,t in zip(ax,['(a) Pauli blocking only','(b) with Thomas--Fermi screening']):
    a_.set_xlabel(r'carrier density $n$ ($r_0^{-3}$)'); a_.set_ylabel(r'$\mu(n)/\mu(n\to0)$'); a_.set_title(t); a_.legend(fontsize=7,loc='upper left')
plt.tight_layout(); plt.savefig(OUT+'manypolaron.pdf'); print('ok')
