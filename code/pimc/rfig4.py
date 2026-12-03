import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
OUT=ROOT+'/../figs/'
noise=np.array([1e-3,3e-3,1e-2])
fig,ax=plt.subplots(1,1,figsize=(5.0,3.1))
ax.errorbar(noise*0.93,[0.92,1.05,1.38],yerr=[0.12,0.33,1.26],fmt='o-',color=C[0],capsize=3,label=r'two-component, $\beta=2$')
ax.errorbar(noise*1.07,[1.32,1.35,1.07],yerr=[0.69,1.41,1.29],fmt='s-',color=C[1],capsize=3,label=r'two-component, $\beta=1$')
ax.plot(noise[:2],[1.43/2.0,2.95/2.0],'k^--',label='free-form memory function')
ax.axhline(1,color='gray',lw=0.8); ax.set_xscale('log'); ax.set_ylim(-0.5,3.2)
ax.set_xlabel('relative noise on $W(\\tau)$'); ax.set_ylabel(r'$\mu_{\rm fit}/\mu_{\rm true}$'); ax.set_title('continuation from exact-form synthetic data')
ax.legend(fontsize=7,loc='upper left'); plt.tight_layout(); plt.savefig(OUT+'cont_test.pdf')
for a,b in [(0.5,30.0),(1.5,40.0),(2.5,80.0)]:
    W=np.load(f'W_{a}_{b}.npy'); G=W.shape[1]; m=W.mean(0); e=W.std(0)/np.sqrt(len(W))
    print(a,'relative error at beta/2',round(e[G//2]/m[G//2],4),' median',round(np.median(e[1:]/m[1:]),4))
