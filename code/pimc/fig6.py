import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
OUT=ROOT+'/../figs/'
mB=np.load('mcmc_results.npy',allow_pickle=True).item(); rA={}; rT={}
for a in ['0.25','1.0','2.0']:
    rA.update(np.load(f'infer2_{a}.npy',allow_pickle=True).item()); rT.update(np.load(f'infer3_{a}.npy',allow_pickle=True).item())
from matplotlib.ticker import NullFormatter, NullLocator
fig,ax=plt.subplots(1,3,figsize=(7.6,2.9)); Ts=np.array([0.5,1.0,2.0])
for k,a in enumerate([0.25,1.0,2.0]):
    def q(c): return np.median(c),np.percentile(c,16),np.percentile(c,84)
    for (lab,dat,mk,col,sh) in [('memory-function family (variational default)',[q(rA[(a,T)]['chain']) for T in Ts],'s',C[0],0.95),
                                 ('memory-function family (dissipative default)',[q(rT[(a,T)]['chain']) for T in Ts],'D',C[2],1.0),
                                 ('Drude + band family',[q(mB[(a,T)]) for T in Ts],'^',C[1],1.05)]:
        d=np.array(dat); ax[k].errorbar(Ts*sh,d[:,0],yerr=[d[:,0]-d[:,1],d[:,2]-d[:,0]],fmt=mk,color=col,capsize=3,ms=4,label=lab)
    ax[k].plot(Ts,[rA[(a,T)]['prior'] for T in Ts],'k--',lw=0.8,label='variational prior')
    ax[k].set_xscale('log'); ax[k].set_yscale('log'); ax[k].set_xticks([0.5,1,2]); ax[k].set_xticklabels(['0.5','1','2'])
    ax[k].xaxis.set_minor_locator(NullLocator()); ax[k].yaxis.set_minor_formatter(NullFormatter())
    ax[k].set_title(rf'$\alpha_H={a:g}$'); ax[k].set_xlabel(r'$k_BT/\hbar\omega_0$')
ax[0].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)')
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=2,fontsize=7,frameon=False)
plt.tight_layout(rect=(0,0.13,1,1)); plt.savefig(OUT+'posterior_mu.pdf'); print('ok')
