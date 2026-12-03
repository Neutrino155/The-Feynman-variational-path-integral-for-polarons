import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
res=pickle.load(open('gridP.pkl','rb')); TT=[0.35,0.5,0.7,1.0,1.4,2.0]; GP=[0.0,0.2,0.4,0.8]
cols={0.0:'k',0.2:C[0],0.4:C[1],0.8:C[2]}
# Fig 1: mobility vs T for each alpha_H, curves in gP
fig,ax=plt.subplots(1,4,figsize=(7.4,2.3),sharey=False)
for k,a in enumerate([0.0,0.25,1.0,2.0]):
    for g in GP:
        mu=[res[(a,g,T)]['mu'] if (a,g,T) in res else np.nan for T in TT]
        if np.all(np.isnan(mu)): continue
        ax[k].loglog(TT,mu,'o-',ms=3,color=cols[g],label=rf'$g_P={g:g}$')
    ax[k].set_title(rf'({"abcd"[k]}) $\alpha_H={a:g}$',fontsize=8); ax[k].set_xlabel(r'$k_BT/\hbar\omega_0$')
    ax[k].set_xticks([0.35,0.5,1,2]); ax[k].set_xticklabels(['0.35','0.5','1','2']); ax[k].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[k].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[1].legend(fontsize=6,loc='lower left')
plt.tight_layout(); plt.savefig('figs_mobP.pdf')
# Fig 2: channel decomposition vs gP at T=1 + spectra at alpha=1
fig,ax=plt.subplots(1,3,figsize=(7.4,2.4))
for a,m in [(0.25,'o'),(1.0,'s'),(2.0,'^')]:
    g=[x for x in GP if (a,x,1.0) in res]
    def pl(vals,sty,c):
        v=np.array(vals); ok=v>2e-3; ax[0].semilogy(np.array(g)[ok],v[ok],sty,color=c,ms=4)
    pl([res[(a,x,1.0)]['mu_coh'] for x in g],m+'-',C[0])
    pl([res[(a,x,1.0)]['mu_inc']-res[(a,x,1.0)]['mu_P'] for x in g],m+'--',C[1])
    pl([res[(a,x,1.0)]['mu_P'] for x in g],m+':',C[2])
ax[0].plot([],[],'-',color=C[0],label='coherent'); ax[0].plot([],[],'--',color=C[1],label='Holstein hopping'); ax[0].plot([],[],':',color=C[2],label='Peierls-assisted')
for a,m in [(0.25,'o'),(1.0,'s'),(2.0,'^')]: ax[0].plot([],[],m,color='gray',label=rf'$\alpha_H={a:g}$')
ax[0].legend(fontsize=5.5,ncol=2,loc='lower right'); ax[0].set_xlabel(r'$g_P$'); ax[0].set_ylabel(r'$\mu$ at $k_BT=\hbar\omega_0$'); ax[0].set_title('(a) channels',fontsize=8)
from scipy.ndimage import uniform_filter1d
for j,a in [(1,0.25),(2,1.0)]:
    for g in GP:
        if (a,g,1.0) not in res or res[(a,g,1.0)]['spec'] is None: continue
        Om,sc,si=res[(a,g,1.0)]['spec']; s=sc+si; dw=Om[1]-Om[0]; s=uniform_filter1d(s,max(1,int(1.0/dw)))
        m=Om<8; ax[j].plot(Om[m],s[m],color=cols[g],label=rf'$g_P={g:g}$')
    ax[j].set_xlabel(r'$\Omega/\omega_0$'); ax[j].set_title(rf'({"abc"[j]}) Re$\,\sigma$, $\alpha_H={a:g}$, $k_BT=\hbar\omega_0$',fontsize=8); ax[j].set_xlim(0,8)
    ax[j].set_ylim(0,None)
ax[1].set_yscale('log'); ax[1].set_ylim(1e-3,None); ax[2].legend(fontsize=6)
plt.tight_layout(); plt.savefig('figs_specP.pdf')
# Fig 3: ground-state energy vs ED
gs=pickle.load(open('gsP.pkl','rb'))
fig,ax=plt.subplots(1,2,figsize=(5.6,2.3))
for k,a in enumerate(sorted(set(x[0] for x in gs))):
    d=sorted([x for x in gs if x[0]==a],key=lambda x:x[1])
    g=[x[1] for x in d]; ax[0].plot(g,[x[2]+2 for x in d],'*',color=C[k],ms=6); ax[0].plot(g,[x[3]+2 for x in d],'-',color=C[k],label=rf'$\alpha_H={a:g}$')
    ax[1].plot(g,[x[3]-x[2] for x in d],'o-',color=C[k],ms=3)
ax[0].set_xlabel(r'$g_P$'); ax[0].set_ylabel(r'$E_0+2J$ ($\hbar\omega_0$)'); ax[0].legend(fontsize=6); ax[0].set_title('(a) bound (lines), ED (stars)',fontsize=8)
ax[1].set_xlabel(r'$g_P$'); ax[1].set_ylabel(r'$E_{\rm bound}-E_{\rm ED}$'); ax[1].set_title('(b) error',fontsize=8)
plt.tight_layout(); plt.savefig('figs_gsP.pdf'); print('figs ok')
