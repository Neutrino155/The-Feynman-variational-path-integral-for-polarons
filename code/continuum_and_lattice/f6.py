from fva import *; from style import *
T0=np.load('T0.npy'); fig,ax=plt.subplots(1,3,figsize=(7.2,2.5))
for i,n in enumerate([1,2,3]):
    a,v,w,F_=np.load(f'hol_n{n}.npy').T
    ax[0].plot(a,F_,color=C[i],label=f'Holstein {n}D'); ax[1].plot(a,v,color=C[i],label=f'$v$, {n}D'); ax[1].plot(a,w,'--',color=C[i])
ax[0].plot(T0[:,0],T0[:,3],color='k',ls='-.',label='Fröhlich 3D')
ax[1].plot(T0[:,0],T0[:,1],'k-.',lw=1,label='$v$, Fröhlich'); ax[1].plot(T0[:,0],T0[:,2],'k:',lw=1)
ax[0].set_xlabel(r'$\alpha$'); ax[0].set_ylabel(r'$E$ ($\hbar\omega_0$, band bottom $=0$)'); ax[0].legend(); ax[0].set_title(r'(a) energy, $\gamma=1$',fontsize=9)
ax[1].set_yscale('log'); ax[1].set_xlabel(r'$\alpha$'); ax[1].set_ylabel(r'$v$ (solid), $w$ (dashed) ($\omega_0$)'); ax[1].legend(fontsize=6.5); ax[1].set_title('(b) parameters',fontsize=9)
R=np.load('rubrene.npy',allow_pickle=True).item()['rows']
ax[2].plot(R[:,0],R[:,4],'o-',ms=3,color=C[0],label='Holstein (parabolic)'); ax[2].plot(R[:,0],R[:,9],'s--',ms=3,color=C[1],label='Fröhlich, same $\\alpha$')
ax[2].axhspan(10,40,color='gray',alpha=0.2,label='measured (single crystal)')
ax[2].set_yscale('log'); ax[2].set_ylim(5,1e5); ax[2].set_xlabel('T (K)'); ax[2].set_ylabel(r'$\mu$ (cm$^2$V$^{-1}$s$^{-1}$)'); ax[2].legend(fontsize=6.5); ax[2].set_title('(c) rubrene hole mobility',fontsize=9)
plt.tight_layout(); plt.savefig(OUT+'my_holstein.pdf'); print('ok')
