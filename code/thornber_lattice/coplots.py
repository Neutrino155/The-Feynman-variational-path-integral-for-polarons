import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
import dressed
from tl import Wp
from niba import rate
OUT1=ROOT+'/../figs/'; OUT2=ROOT+'/../figs/'
b=np.load('bench4.npy',allow_pickle=True).item(); g=np.load('grid.npy',allow_pickle=True).item()
Ts=[0.5,1.0,2.0]; AL=[0.25,1.0,2.0]
# 1. W(tau) 3x3
fig,ax=plt.subplots(3,3,figsize=(7.4,6.4))
for i,a in enumerate(AL):
    for j,T in enumerate(Ts):
        r=b[(a,T)]; A=ax[i,j]
        A.plot(r['tau'],r['Wex'],'k*',ms=4,label='exact (path sampling)')
        A.plot(r['tau'],r['WB'],'-',color=C[0],label='variational')
        A.text(0.97,0.06,f"{100*r['devB']:.1f}%",transform=A.transAxes,ha='right',fontsize=7,color=C[0])
        if i==0: A.set_title(rf'$k_BT={T:g}\hbar\omega_0$')
        if j==0: A.set_ylabel(rf'$\alpha_H={a:g}$'+'\n'+r'$W(\tau)$')
        if i==2: A.set_xlabel(r'$\omega_0\tau$')
ax[0,0].legend(fontsize=6.5,loc='center right')
plt.tight_layout(); plt.savefig(OUT1+'coplot_W.pdf'); plt.savefig(OUT2+'coplot_W.pdf')
# 2. 1D mobility vs limits
from lat_mu import solveF_T1, mu_T1
TG=[0.25,0.35,0.5,0.7,1.0,1.4,2.0,3.0]
fig,ax=plt.subplots(1,3,figsize=(7.6,2.7))
for k,a in enumerate([0.25,1.0,2.0]):
    A=ax[k]; mu=[g[(a,T)]['mu'] for T in TG]
    A.loglog(TG,mu,'o-',ms=3,color=C[0],label='variational')
    fva=[];
    for T in TG:
        Jp,_=solveF_T1(a,1.0,1/T,1); m,_=mu_T1(Jp,a,1.0,1/T); fva.append(m)
    A.loglog(TG,fva,'--',color=C[1],label='memory function, renormalised walk')
    nib=[rate(2*a,1.0,1/T,gam=0.1)/T for T in TG]
    A.loglog(TG,nib,':',color=C[2],lw=1.5,label='small-polaron hopping (NIBA)')
    A.set_title(rf'$\alpha_H={a:g}$'); A.set_xlabel(r'$k_BT/\hbar\omega_0$')
    from matplotlib.ticker import FixedLocator, NullLocator
    A.xaxis.set_major_locator(FixedLocator([0.25,0.5,1,2])); A.xaxis.set_minor_locator(NullLocator()); A.set_xticklabels(['0.25','0.5','1','2'])
ax[0].set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)')
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,fontsize=7,frameon=False)
plt.tight_layout(rect=(0,0.1,1,1)); plt.savefig(OUT1+'coplot_limits.pdf'); plt.savefig(OUT2+'coplot_limits.pdf')
# 3. 3D vs DMFT mobility per alpha
v=np.load('vs_dmft.npy',allow_pickle=True).item(); d=np.load(ROOT+'/dmft_comparison/mu_scan.npy',allow_pickle=True).item()
fig,ax=plt.subplots(2,3,figsize=(7.6,4.8)); ax=ax.ravel()
for k,a in enumerate([0.2,0.5,1.0,1.5,2.0,3.0]):
    A=ax[k]; i=d['al'].index(a); Td=d['Ts']; md=np.where(np.isfinite(d['mu2'][i]),d['mu2'][i],d['mu'][i])
    ok=~(np.isfinite(d['mu2'][i])&(np.abs(d['mu2'][i]/d['mu'][i]-1)>0.2))
    A.loglog(Td[ok],md[ok],'s-',ms=3,color=C[1],label='DMFT')
    A.loglog(Td[~ok],md[~ok],'s',ms=4,mfc='none',color=C[1],label='DMFT (not converged)')
    Tv=sorted(T for (aa,T) in v if aa==a); A.loglog(Tv,[v[(a,T)]['var'] for T in Tv],'o-',ms=3,color=C[0],label='variational')
    from matplotlib.ticker import NullFormatter
    A.yaxis.set_minor_formatter(NullFormatter()); A.set_title(rf'$\alpha_H={a:g}$'); A.set_xlim(0.22,5.5)
    A.xaxis.set_major_locator(FixedLocator([0.25,0.5,1,2,4])); A.xaxis.set_minor_locator(NullLocator()); A.set_xticklabels(['0.25','0.5','1','2','4'])
    if k>=3: A.set_xlabel(r'$k_BT/\hbar\omega_0$')
    if k%3==0: A.set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)')
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,fontsize=7,frameon=False)
plt.tight_layout(rect=(0,0.06,1,1)); plt.savefig(OUT2+'coplot_dmft_mu.pdf')
# 4. 3D spectra per alpha
o=np.load(ROOT+'/dmft_comparison/optics.npy',allow_pickle=True).item(); Om=o['Om']
def sm(y,W,w=0.5):
    k=max(1,int(round(w/(W[1]-W[0])))); return np.convolve(y,np.ones(2*k+1)/(2*k+1),mode='same')
fig,ax=plt.subplots(1,5,figsize=(7.6,2.5),sharey=True)
for k,a in enumerate([0.5,1.0,1.5,2.0,3.0]):
    A=ax[k]; r=dressed.solve(a,1.0,dim=3); m=Wp<30
    A.semilogy(Om,sm(np.clip(o['res'][a],1e-8,None),Om),'-',color=C[1],label='DMFT')
    A.semilogy(Wp[m],sm(r['resig'],Wp)[m],'-',color=C[0],label='variational')
    A.axvline(2*6*a,color='gray',ls=':',lw=0.8)
    A.set_ylim(1e-5,2); A.set_xlim(0,30); A.set_title(rf'$\alpha_H={a:g}$'); A.set_xlabel(r'$\Omega/\omega_0$')
ax[0].set_ylabel(r'Re $\mu(\Omega)$')
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=2,fontsize=7,frameon=False)
plt.tight_layout(rect=(0,0.1,1,1)); plt.savefig(OUT2+'coplot_dmft_spectra.pdf'); print('ok')
