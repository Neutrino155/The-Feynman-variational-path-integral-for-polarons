import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
from style import *
OUT=ROOT+'/../figs/'
plt.rcParams.update({'axes.titlesize':9})
w=sys.argv[1:]
if 'gauss' in w:
    m3=np.load('multiN3.npy'); m2=np.load('multiN.npy')
    opt={3:0.0032750603866347205,5:0.008569579739073241,7:0.012131799502981266}
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.2))
    ax[0].plot(m3[:,0],m3[:,1]-m3[:,2],'o-',ms=3.5,color=C[0],label='$N=2$')
    ax[0].plot(m3[:,0],m3[:,1]-m3[:,3],'s-',ms=3.5,color=C[1],label='$N=3$')
    ka=np.array(list(opt)); kv=np.array(list(opt.values()))
    ax[0].errorbar(ka,kv,yerr=5e-4,fmt='k*',ms=8,capsize=3,label='optimal Gaussian (iterated)')
    ax[0].set_xlabel(r'$\alpha$'); ax[0].set_ylabel(r'$E_{N=1}-E$ ($\hbar\omega_0$)'); ax[0].set_title('(a) gain over Feynman at $T=0$')
    ax[0].legend(fontsize=7,loc='upper left')
    d=np.load('optg_7.0.npy',allow_pickle=True).item(); t=d['tau']; m=(t>1e-3)&(t<40)
    a=7.0; v,w_=d['v'],d['w']
    Kopt=a/(3*np.sqrt(np.pi))*np.exp(-t)*d['G']**-1.5; KF=2*(w_*(v**2-w_**2)/4)*np.exp(-w_*t)
    for k,aa in enumerate([3.0,5.0,7.0]):
        dd=np.load(f'optg_{aa}.npy',allow_pickle=True).item(); tt=dd['tau']; mm=(tt>1e-2)&(tt<40)
        ax[1].semilogx(tt[mm],(dd['G'][mm]-dd['GF'][mm])/dd['GF'][mm],color=C[k],label=rf'$\alpha={aa:g}$')
    ax[1].axhline(0,color='gray',lw=0.6)
    ax[1].set_xlabel(r'$\omega_0\tau$'); ax[1].set_ylabel(r'$(G_{\rm opt}-G_{\rm F})/G_{\rm F}$'); ax[1].set_title(r'(b) optimal vs Feynman mean-square displacement')
    ax[1].legend(fontsize=7,loc='lower left')
    plt.tight_layout(); plt.savefig(OUT+'gauss_hierarchy.pdf'); print('gauss ok')
if 'thornber' in w:
    fig,ax=plt.subplots(1,3,figsize=(7.6,2.8))
    for i,a in enumerate([1.0,3.0]):
        d=np.load(f'thornber_{a}_1.0.npy',allow_pickle=True).item(); W=d['W']
        s0=1j/(W-d['S0'])
        ax[0].plot(W,-d['S0'].imag,color=C[i],label=rf'FHIP, $\alpha={a:g}$')
        Sg=W-1j/d['sig']
        ax[0].plot(W,-Sg.imag,'--',color=C[i],label=rf'self-consistent, $\alpha={a:g}$')
        ax[1].plot(W,s0.real,color=C[i]); ax[1].plot(W,d['sig'].real,'--',color=C[i])
        t=d['t']; m=(t>0.05)&(t<40)
        ax[2].loglog(t[m],d['Gtr'][m].real,color=C[i]); ax[2].loglog(t[m],d['G'][m].real,'--',color=C[i])
    ax[0].set_xlim(0,15); ax[0].set_xlabel(r'$\Omega/\omega_0$'); ax[0].set_ylabel(r'$\Gamma(\Omega)$'); ax[0].set_title('(a) memory function')
    ax[1].set_xlim(0,15); ax[1].set_xlabel(r'$\Omega/\omega_0$'); ax[1].set_ylabel(r'Re $\sigma(\Omega)$'); ax[1].set_title('(b) conductivity')
    ax[2].set_xlabel(r'$\omega_0 t$'); ax[2].set_ylabel(r'Re $G(t)$'); ax[2].set_title(r'(c) real-time $G$')
    h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=4,fontsize=7,frameon=False,bbox_to_anchor=(0.5,-0.04))
    plt.tight_layout(rect=(0,0.08,1,1)); plt.savefig(OUT+'thornber.pdf'); print('thornber ok')
if 'tf' in w:
    d=np.load('tf.npy',allow_pickle=True).item(); V=d['V']
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
    for i,(k,E) in enumerate(d['out'].items()):
        a,b=k; ls='-' if b==1.0 else '--'; col=C[0] if a==1 else C[1]
        lab=rf'$\alpha={a:g}$, $k_BT={1/b:.2g}\hbar\omega_0$'
        ax[0].plot(V,E,ls,color=col,label=lab)
        ax[1].plot(E,V,ls,color=col,label=lab)
    ax[0].set_xlabel(r'drift velocity $V$ ($r_0\omega_0$)'); ax[0].set_ylabel(r'field $eE$ ($\hbar\omega_0/r_0$)'); ax[0].set_title('(a) friction force')
    ax[1].set_xlabel(r'field $eE$'); ax[1].set_ylabel(r'$V$'); ax[1].set_title('(b) velocity--field (multi-valued above the peak)')
    ax[0].legend(fontsize=7,loc='upper left')
    plt.tight_layout(); plt.savefig(OUT+'thornber_feynman.pdf'); print('tf ok')
