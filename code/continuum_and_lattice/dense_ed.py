import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from scipy.special import expi
from scipy.optimize import minimize_scalar
from lattice import solve_mem
ed=np.load('ed1d.npy'); ms=np.load('memscan1d.npy')
aE=ms[:,0]; E1p=ms[:,1]; E2p=ms[:,2]; Eex=ed[:,1]; spread=np.abs(ed[:,1]-ed[:,2])
aa=np.linspace(0.1,4.2,60); E1=[];E2=[]; Jp=1.0
for a in aa:
    g2=2*a
    f=lambda lk: -2*np.exp(lk)*(1+np.log(1/np.exp(lk)))-g2/np.sqrt(1+4*np.exp(lk))+2
    r=minimize_scalar(f,bounds=(-14,0.5),method='bounded'); E1.append(r.fun); Jp=np.exp(r.x)
    rates,E=solve_mem(a,1.0,1,Jp); E2.append(E+2)
E1=np.array(E1); E2=np.array(E2)
np.save('dense_ed.npy',np.c_[aa,E1,E2])
# check against previous scan
print('check vs old scan at grid points: max |dE1|',np.max(np.abs(np.interp(aE,aa,E1)-E1p)),' max |dE2|',np.max(np.abs(np.interp(aE,aa,E2)-E2p)))
g2=2*aa; pt=-g2/np.sqrt(5.0)
ab=np.linspace(1.2,4.2,80); gg=2*ab; sc=-gg-2*np.exp(-gg)-2*np.exp(-2*gg)*(expi(2*gg)-np.euler_gamma-np.log(2*gg))+2
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
ax[0].plot(aa,pt/aa,'--',color=C[2],label='2nd-order PT'); ax[0].plot(ab,sc/ab,':',color=C[3],lw=1.8,label='strong-coupling PT')
ax[0].plot(aa,E1/aa,'-',color=C[0],label='renormalised walk'); ax[0].plot(aa,E2/aa,'-',color=C[1],label='memory walk')
ax[0].plot(aE,Eex/aE,'k*',ms=7,label='exact diagonalisation')
ax[0].set_xlabel(r'$\alpha_H$'); ax[0].set_ylabel(r'$(E+2J)/\alpha_H$ ($\hbar\omega_0$)'); ax[0].set_ylim(-1.65,-0.85); ax[0].set_xlim(0,4.25)
ax[0].set_title(r'(a) ground-state energy, 1D, $\gamma=1$',fontsize=8); ax[0].legend(loc='lower left',fontsize=7)
r1=(np.interp(aE,aa,E1)-Eex)/np.abs(Eex); r2=(np.interp(aE,aa,E2)-Eex)/np.abs(Eex)
ax[1].semilogy(aE,r1,'o-',ms=3.5,color=C[0],label='renormalised walk'); ax[1].semilogy(aE,r2,'s-',ms=3.5,color=C[1],label='memory walk')
ax[1].set_ylim(1e-4,0.3); ax[1].set_xlim(0,4.25)
ax[1].set_xlabel(r'$\alpha_H$'); ax[1].set_ylabel(r'$(E_{\rm bound}-E_{\rm ED})/|E_{\rm ED}|$'); ax[1].set_title('(b) relative error of the bounds',fontsize=8); ax[1].legend(loc='lower left',fontsize=7)
plt.tight_layout(); plt.savefig(ROOT+'/../figs/lat_ed.pdf'); print('ok; max ED spread',spread.max())
