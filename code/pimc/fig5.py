import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
OUT=ROOT+'/../figs/'
mB=np.load('mcmc_results.npy',allow_pickle=True).item(); rA={}
for a in ['0.25','1.0','2.0']: rA.update(np.load(f'infer2_{a}.npy',allow_pickle=True).item())
rI=np.load('infer_results.npy',allow_pickle=True).item()
fig,ax=plt.subplots(1,3,figsize=(7.6,2.8),sharey=False)
Ts=np.array([0.5,1.0,2.0])
for k,a in enumerate([0.25,1.0,2.0]):
    fva=[rA[(a,T)]['prior'] for T in Ts]
    A=np.array([[np.median(rA[(a,T)]['chain']),np.percentile(rA[(a,T)]['chain'],16),np.percentile(rA[(a,T)]['chain'],84)] for T in Ts])
    B=np.array([[np.median(mB[(a,T)]),np.percentile(mB[(a,T)],16),np.percentile(mB[(a,T)],84)] for T in Ts])
    ax[k].semilogy(Ts,fva,'k--o',ms=4,label='variational prior')
    ax[k].errorbar(Ts*0.97,A[:,0],yerr=[A[:,0]-A[:,1],A[:,2]-A[:,0]],fmt='s',color=C[0],capsize=3,label='posterior, memory-function family')
    ax[k].errorbar(Ts*1.03,B[:,0],yerr=[B[:,0]-B[:,1],B[:,2]-B[:,0]],fmt='^',color=C[1],capsize=3,label='posterior, Drude + band family')
    ax[k].set_xscale('log'); ax[k].set_xticks([0.5,1,2]); ax[k].set_xticklabels(['0.5','1','2'])
    from matplotlib.ticker import NullFormatter, NullLocator
    ax[k].xaxis.set_minor_locator(NullLocator()); ax[k].yaxis.set_minor_formatter(NullFormatter())
    ax[k].set_title(rf'$\alpha_H={a:g}$'); ax[k].set_xlabel(r'$k_BT/\hbar\omega_0$')
ax[0].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)')
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,fontsize=7,frameon=False)
plt.tight_layout(rect=(0,0.09,1,1)); plt.savefig(OUT+'posterior_mu.pdf'); print('ok')
