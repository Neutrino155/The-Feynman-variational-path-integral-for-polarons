import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, NullLocator, NullFormatter
OUT=ROOT+'/../figs/'
r=np.load('grid.npy',allow_pickle=True).item()
AL=[0.1,0.25,0.5,0.75,1.0,1.5,2.0,3.0]; TS=[0.25,0.35,0.5,0.7,1.0,1.4,2.0,3.0]
mu=np.array([[r[(a,T)]['mu'] for T in TS] for a in AL]); fg=np.array([[r[(a,T)]['f'] for T in TS] for a in AL])
coh=np.array([[r[(a,T)]['mu_coh']/r[(a,T)]['mu'] for T in TS] for a in AL])
cols=plt.cm.viridis(np.linspace(0,0.92,len(AL)))
fig,ax=plt.subplots(1,3,figsize=(7.6,2.9))
for i,a in enumerate(AL):
    ax[0].loglog(TS,mu[i],'o-',ms=3,color=cols[i],label=rf'{a:g}')
    pd=fg[i]>0.5; ax[0].loglog(np.array(TS)[pd],mu[i][pd],'o',ms=5,mfc='none',color=cols[i])
ax[0].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[0].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)'); ax[0].set_title('(a) mobility vs temperature')
ax[0].xaxis.set_major_locator(FixedLocator([0.25,0.5,1,2])); ax[0].xaxis.set_minor_locator(NullLocator()); ax[0].set_xticklabels(['0.25','0.5','1','2'])
for k,T in enumerate([0.35,0.7,1.4,3.0]):
    j=TS.index(T); ax[1].semilogy(AL,mu[:,j],'s-',ms=3,color=C[k],label=rf'$k_BT={T:g}$')
ax[1].set_xlabel(r'$\alpha_H$'); ax[1].set_ylabel(r'$\mu_{\rm DC}$'); ax[1].set_title('(b) mobility vs coupling'); ax[1].legend(fontsize=6.5)
A,Tg=np.meshgrid(AL,TS,indexing='ij')
pc=ax[2].pcolormesh(Tg,A,mu,norm=LogNorm(),cmap='viridis',shading='gouraud',rasterized=True)
ax[2].contour(Tg,A,fg,levels=[0.5],colors='w',linewidths=1.2,linestyles='--')
ax[2].contour(Tg,A,coh,levels=[0.5],colors='r',linewidths=1.2)
ax[2].set_xscale('log'); ax[2].xaxis.set_major_locator(FixedLocator([0.25,0.5,1,2])); ax[2].xaxis.set_minor_locator(NullLocator()); ax[2].set_xticklabels(['0.25','0.5','1','2'])
ax[2].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[2].set_ylabel(r'$\alpha_H$'); ax[2].set_title(r'(c) $\mu_{\rm DC}$ map'); ax[2].grid(False)
cb=fig.colorbar(pc,ax=ax[2],pad=0.02); cb.ax.tick_params(labelsize=6)
from matplotlib.lines import Line2D
h,l=ax[0].get_legend_handles_labels()
h+= [Line2D([],[],color='k',ls='--',lw=1.2),Line2D([],[],color='r',lw=1.2)]; l=[r'$\alpha_H=$'+x for x in l]+['(c) dressing transition $f/g=1/2$','(c) coherent fraction $1/2$']
fig.legend(h,l,loc='lower center',ncol=6,fontsize=6.3,frameon=False)
plt.tight_layout(rect=(0,0.12,1,1)); plt.savefig(OUT+'closure_mobility_map.pdf')
# conductivity spectra
def sm(y,W,w=0.5):
    k=max(1,int(round(w/(W[1]-W[0])))); return np.convolve(y,np.ones(2*k+1)/(2*k+1),mode='same')
fig,ax=plt.subplots(1,3,figsize=(7.6,2.9))
for i,a in enumerate(AL):
    d=r[(a,1.0)]; ax[0].semilogy(d['W'],sm(d['resig'],d['W']),color=cols[i],lw=1,label=rf'{a:g}')
ax[0].set_ylim(1e-4,5); ax[0].set_xlim(0,25); ax[0].set_xlabel(r'$\Omega/\omega_0$'); ax[0].set_ylabel(r'Re $\sigma(\Omega)$'); ax[0].set_title(r'(a) $k_BT=\hbar\omega_0$'); ax[0].legend(title=r'$\alpha_H$',fontsize=6,title_fontsize=6.5,ncol=2)
tc=plt.cm.plasma(np.linspace(0,0.85,len(TS)))
for j,T in enumerate(TS):
    d=r[(1.5,T)]; ax[1].semilogy(d['W'],sm(d['resig'],d['W']),color=tc[j],lw=1,label=rf'{T:g}')
ax[1].set_ylim(1e-4,2); ax[1].set_xlim(0,25); ax[1].set_xlabel(r'$\Omega/\omega_0$'); ax[1].set_title(r'(b) $\alpha_H=1.5$'); ax[1].legend(title=r'$k_BT$',fontsize=6,title_fontsize=6.5,ncol=2)
Wg=r[(1.0,1.0)]['W']; S=np.array([np.clip(sm(r[(a,1.0)]['resig'],Wg),1e-5,None) for a in AL])
Wm,Am=np.meshgrid(Wg,AL)
pc=ax[2].pcolormesh(Wm,Am,S,norm=LogNorm(vmin=1e-4,vmax=1),cmap='magma',shading='gouraud',rasterized=True)
ax[2].plot(2*2*np.array(AL),AL,'c--',lw=1,label=r'$2E_p$'); ax[2].set_xlim(0,25); ax[2].legend(fontsize=6.5,loc='lower right')
ax[2].set_xlabel(r'$\Omega/\omega_0$'); ax[2].set_ylabel(r'$\alpha_H$'); ax[2].set_title(r'(c) Re $\sigma$ map, $k_BT=\hbar\omega_0$'); ax[2].grid(False)
cb=fig.colorbar(pc,ax=ax[2],pad=0.02); cb.ax.tick_params(labelsize=6)
plt.tight_layout(); plt.savefig(OUT+'closure_spectra.pdf'); print('ok')
