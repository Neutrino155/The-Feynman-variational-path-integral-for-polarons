import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
from style import *
from matplotlib.colors import LogNorm
OUT=ROOT+'/../figs/'
plt.rcParams.update({'axes.titlesize':9})
w=sys.argv[1:]
if 'maps' in w:
    d=np.load('thermgrid.npy',allow_pickle=True).item(); al=d['al']; Ts=d['Ts']; o=d['out']
    o=np.where(np.isfinite(o),o,np.nan); o[...,2]=np.where(o[...,2]>50,np.nan,o[...,2]); v,ww,F=o[...,0],o[...,1],o[...,2]
    a3=al[al<=12]; i3=al<=12
    a2=np.linspace(0.25,11.5,40); a3eq=3*np.pi/4*a2
    def scale2d(Z): return np.array([[np.interp(x,al[np.isfinite(Z[:,j])],Z[np.isfinite(Z[:,j]),j]) for j in range(len(Ts))] for x in a3eq])
    fields=[('$F/\\alpha$ ($\\hbar\\omega_0$)',F/al[:,None],'RdBu_r',None),('$v$ ($\\omega_0$)',v,'viridis','log'),('$w$ ($\\omega_0$)',ww,'viridis','log'),('$v^2/w^2$',v**2/ww**2,'magma','log')]
    fig,ax=plt.subplots(2,4,figsize=(7.6,4.4),sharey=True)
    for r,(lab_d,aa,get) in enumerate([('3D',a3,lambda Z:Z[i3]),('2D',a2,scale2d)]):
        for c,(lab,Z,cm,sc) in enumerate(fields):
            Zp=get(Z)
            if r==1 and c==0: Zp=2/3*Zp*(3*np.pi/4)  # F2D/a2 = (2/3)F3D(a3)/a3 * (3pi/4)
            A,T=np.meshgrid(aa,Ts,indexing='ij')
            if c==0:
                from matplotlib.colors import TwoSlopeNorm
                Zm=np.ma.masked_invalid(Zp); pc=ax[r,c].pcolormesh(A,T,Zm,cmap=cm,shading='gouraud',rasterized=True,norm=TwoSlopeNorm(vcenter=0,vmin=-3,vmax=max(np.nanmax(Zp),0.02)))
                ax[r,c].contour(A,T,Zp,levels=[0],colors='k',linewidths=0.8)
            else:
                pc=ax[r,c].pcolormesh(A,T,np.ma.masked_invalid(Zp),cmap=cm,shading='gouraud',rasterized=True,norm=LogNorm())
            ax[r,c].grid(False); ax[r,c].set_yscale('log'); cb=fig.colorbar(pc,ax=ax[r,c],pad=0.02,fraction=0.07); cb.ax.tick_params(labelsize=6)
            if c>0:
                from matplotlib.ticker import LogLocator, NullFormatter, LogFormatterSciNotation
                cb.ax.yaxis.set_major_locator(LogLocator(numticks=4)); cb.ax.yaxis.set_minor_formatter(NullFormatter())
            ax[r,c].set_title(f'{lab_d}: {lab}',fontsize=7.5)
            if r==1: ax[r,c].set_xlabel(r'$\alpha$')
            ax[r,c].grid(False)
        ax[r,0].set_ylabel(r'$k_BT/\hbar\omega_0$')
    plt.tight_layout(); plt.savefig(OUT+'thermal_maps.pdf'); print('maps ok')
if 'cond' in w:
    d=np.load('condmap.npy',allow_pickle=True).item(); al=d['al']; W=d['W']; R=np.clip(d['R'],1e-4,None)
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
    A,Wg=np.meshgrid(al,W,indexing='ij')
    pc=ax[0].pcolormesh(Wg,A,R,cmap='magma',norm=LogNorm(vmin=1e-3,vmax=R.max()),shading='gouraud',rasterized=True)
    cb=fig.colorbar(pc,ax=ax[0],pad=0.02); cb.set_label(r'Re $\sigma$')
    ax[0].set_xlabel(r'$\Omega/\omega_0$'); ax[0].set_ylabel(r'$\alpha$'); ax[0].set_title(r'(a) Re $\sigma(\Omega)$, $k_BT=\hbar\omega_0/3$')
    for k,a in enumerate([1,3,5,7]):
        i=np.argmin(abs(al-a)); ax[1].plot(W,d['R'][i]*1.0,color=C[k],label=rf'$\alpha={a}$')
    ax[1].set_yscale('log'); ax[1].set_ylim(1e-3,1); ax[1].set_xlabel(r'$\Omega/\omega_0$'); ax[1].set_ylabel(r'Re $\sigma(\Omega)$'); ax[1].set_title('(b) cuts'); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT+'cond_map.pdf'); print('cond ok')
if 'mob' in w:
    d=np.load('mobplanck.npy',allow_pickle=True).item(); Ts=d['Ts']
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
    for k,(a,m) in enumerate(d['res'].items()): ax[0].loglog(Ts,m,'o-',ms=3,color=C[k],label=rf'FHIP, $\alpha={a:g}$')
    ax[0].loglog(Ts,1/Ts,'k--',lw=1,label=r'Planckian: $\mu=e\hbar/m_0k_BT$')
    ax[0].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[0].set_ylabel(r'$\mu$ ($e/m_0\omega_0$)'); ax[0].set_title('(a) DC mobility'); ax[0].legend(fontsize=7)
    for k,(T,s) in enumerate(d['sw'].items()): ax[1].plot(d['W'],s,color=C[k],label=rf'$k_BT={T:g}\hbar\omega_0$')
    ax[1].set_xlabel(r'$\Omega/\omega_0$'); ax[1].set_ylabel(r'Re $\mu(\Omega)$ ($e/m_0\omega_0$)'); ax[1].set_title(r'(b) frequency-dependent mobility, $\alpha=6$'); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT+'mob_planck.pdf'); print('mob ok')
if 'specN' in w:
    d=np.load('specN.npy',allow_pickle=True).item(); W=d['W']
    fig,ax=plt.subplots(2,3,figsize=(7.6,4.4),sharex=True)
    for c,a in enumerate([3.0,5.0,7.0]):
        for N,ls in [(1,'-'),(2,'--')]:
            S=d['out'][(a,N)]; G=-S.imag; sig=G/((W-S.real)**2+G**2)
            ax[0,c].plot(W,G,ls,color=C[N-1],label=f'$N={N}$'); ax[1,c].plot(W,np.clip(sig,0,None),ls,color=C[N-1],label=f'$N={N}$')
        ax[0,c].set_title(rf'$\alpha={a:g}$'); ax[1,c].set_xlabel(r'$\Omega/\omega_0$'); ax[1,c].set_xlim(0,30)
        ax[1,c].set_ylim(0,None)
    ax[0,0].set_ylabel(r'$\Gamma(\Omega)$'); ax[1,0].set_ylabel(r'Re $\sigma(\Omega)$'); ax[0,0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT+'specN.pdf'); print('specN ok')
