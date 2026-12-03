import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from scipy.ndimage import uniform_filter1d
r=pickle.load(open('rub3d.pkl','rb')); r1=pickle.load(open('rub.pkl','rb')); TK=[100,150,200,250,300,350,400]; wH=149.9
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))
for a,c,l3,l2 in [(0,C[0],r'$\mu_b$ 3D',r'$\mu_b$ 2D'),(1,C[1],r'$\mu_c$ 3D',r'$\mu_c$ 2D'),(2,C[2],r'$\mu_a$ 3D (interlayer)',None)]:
    ax[0].loglog(TK,[r[('3D','A',T)][a]['mu'] for T in TK],'o-',ms=3,color=c,label=l3)
    if l2: ax[0].loglog(TK,[r[('2D','A',T)][a]['mu'] for T in TK],'--',color=c,lw=1,label=l2)
ax[0].loglog(TK,[r1[('full',T)]['mu']*7.831 for T in TK],':',color='k',lw=1,label=r'$\mu_b$ 1D chain')
ax[0].set_xlabel('$T$ (K)'); ax[0].set_ylabel(r'$\mu$ (cm$^2$/Vs)'); ax[0].legend(fontsize=6,ncol=2)
ax[0].set_xticks([100,200,300,400]); ax[0].set_xticklabels(['100','200','300','400']); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_title('(a) hole mobility tensor',fontsize=8)
scale={0:1.0,1:(14.43/7.19)**2}
for a,c in [(0,C[0]),(1,C[1])]:
    for T,ls in [(300,'-'),(150,'--')]:
        Om,sc,si=r[('3D','A',T)][a]['spec']; s=(sc+si)*scale[a]; dw=Om[1]-Om[0]; s=uniform_filter1d(s,max(1,int(0.02/dw)))
        E=Om*wH; m=E<400; ax[1].semilogy(E[m],s[m],ls,color=c,lw=1.1,label=f'$\\sigma_{{{"bc"[a]}{"bc"[a]}}}$, {T} K')
ax[1].axvline(wH,color='gray',lw=0.6,ls=':'); ax[1].set_ylim(3e-3,None)
ax[1].set_xlabel(r'$\hbar\Omega$ (meV)'); ax[1].set_ylabel(r'Re$\,\sigma(\Omega)/n$ ($e^2b^2/\hbar$)'); ax[1].legend(fontsize=6)
ax[1].set_title('(b) optical conductivity (3D)',fontsize=8)
plt.tight_layout(); plt.savefig('figs_rub3d.pdf'); print('ok')
