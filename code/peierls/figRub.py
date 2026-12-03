import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from scipy.ndimage import uniform_filter1d
r=pickle.load(open('rub.pkl','rb')); TK=[100,150,200,250,300,350,400]; mu_unit=7.831; wH=149.9
fig,ax=plt.subplots(1,3,figsize=(7.4,2.5))
for lab,c,nm in [('full',C[0],r'$E_P$ along $b$'),('half',C[1],r'$E_P/2$ along $b$'),('holstein',C[2],'Holstein only')]:
    ax[0].loglog(TK,[r[(lab,T)]['mu']*mu_unit for T in TK],'o-',ms=3,color=c,label=nm)
ax[0].set_ylim(20,3000); ax[0].set_xlabel('$T$ (K)'); ax[0].set_ylabel(r'$\mu$ (cm$^2$/Vs)'); ax[0].legend(fontsize=6)
ax[0].set_xticks([100,200,300,400]); ax[0].set_xticklabels(['100','200','300','400']); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_title('(a) mobility along $b$',fontsize=8)
ax[1].semilogy(TK,[r[('full',T)]['coh']*mu_unit for T in TK],'o-',ms=3,color=C[0],label='coherent band')
ax[1].semilogy(TK,[r[('full',T)]['P']*mu_unit for T in TK],'s:',ms=3,color=C[2],label='Peierls-assisted')
ax[1].semilogy(TK,[max(r[('full',T)]['inc']-r[('full',T)]['P'],1e-6)*mu_unit for T in TK],'^--',ms=3,color=C[1],label='Holstein hopping')
ax[1].set_ylim(1e-3,300); ax[1].set_xlabel('$T$ (K)'); ax[1].legend(fontsize=6); ax[1].set_title(r'(b) channels ($E_P$ along $b$)',fontsize=8)
for T,c in [(150,C[3]),(300,C[0])]:
    Om,sc,si=r[('full',T)]['spec']; s=sc+si; dw=Om[1]-Om[0]; s=uniform_filter1d(s,max(1,int(0.02/dw)))
    E=Om*wH; m=E<450; ax[2].semilogy(E[m],s[m],color=c,label=f'{T} K')
ax[2].axvline(wH,color='gray',lw=0.6,ls='--'); ax[2].text(wH*1.04,0.02,r'$\hbar\omega_H$',fontsize=7,color='gray')
ax[2].set_xlabel(r'$\hbar\Omega$ (meV)'); ax[2].set_ylabel(r'Re$\,\sigma(\Omega)/n$ ($e^2a^2/\hbar$)'); ax[2].set_ylim(1e-2,None); ax[2].legend(fontsize=6)
ax[2].set_title('(c) optical conductivity',fontsize=8)
plt.tight_layout(); plt.savefig('figs_rubrene.pdf'); print('ok')
