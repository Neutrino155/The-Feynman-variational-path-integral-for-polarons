import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
import dressed
from tl import Wp
v=np.load('vs_dmft.npy',allow_pickle=True).item(); o=np.load(ROOT+'/dmft_comparison/optics.npy',allow_pickle=True).item()
OUT=ROOT+'/../figs/'
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
for k,a in enumerate([0.2,0.5,1.0,2.0,3.0]):
    Ts=sorted(T for (aa,T) in v if aa==a)
    ax[0].loglog(Ts,[v[(a,T)]['var'] for T in Ts],'o-',ms=3,color=C[k],label=rf'$\alpha_H={a:g}$')
    ax[0].loglog(Ts,[v[(a,T)]['dmft'] for T in Ts],'s--',ms=3,mfc='none',color=C[k])
ax[0].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[0].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)'); ax[0].set_title('(a) 3D mobility: variational (solid), DMFT (dashed)',fontsize=8)
ax[0].legend(fontsize=6.5,loc='lower left')
from matplotlib.ticker import FixedLocator, NullLocator
ax[0].xaxis.set_major_locator(FixedLocator([0.6,1,2,4])); ax[0].xaxis.set_minor_locator(NullLocator()); ax[0].set_xticklabels(['0.6','1','2','4'])
def sm(y,W,w=0.5):
    k=max(1,int(round(w/(W[1]-W[0])))); return np.convolve(y,np.ones(2*k+1)/(2*k+1),mode='same')
for k,a in enumerate([1.0,2.0,3.0]):
    r=dressed.solve(a,1.0,dim=3); m=Wp<25
    ax[1].semilogy(Wp[m],sm(r['resig'],Wp)[m],'-',color=C[k+2],label=rf'variational, $\alpha_H={a:g}$')
    Om=o['Om']; ax[1].semilogy(Om,sm(np.clip(o['res'][a],1e-8,None),Om),'--',color=C[k+2],label=rf'DMFT, $\alpha_H={a:g}$')
ax[1].set_ylim(1e-5,1); ax[1].set_xlabel(r'$\Omega/\omega_0$'); ax[1].set_ylabel(r'Re $\mu(\Omega)$'); ax[1].set_title(r'(b) 3D optical mobility, $k_BT=\hbar\omega_0$ (smoothed)',fontsize=8); ax[1].legend(fontsize=6,loc='upper right',ncol=1)
plt.tight_layout(); plt.savefig(OUT+'var_vs_dmft.pdf'); print('ok')
