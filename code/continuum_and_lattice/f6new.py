import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
from fva import *; from style import *
OUT=ROOT+'/../figs/'
T0=np.load('T0.npy'); fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
for i,n in enumerate([1,2,3]):
    a,v,w,F_=np.load(f'hol_n{n}.npy').T
    ax[0].plot(a,F_,color=C[i],label=f'parabolic Holstein, {n}D'); ax[1].plot(a,v,color=C[i],label=f'$v$, {n}D'); ax[1].plot(a,w,'--',color=C[i])
ax[0].plot(T0[:,0],T0[:,3],color='k',ls='-.',label='Fröhlich, 3D')
ax[1].plot(T0[:,0],T0[:,1],'k-.',lw=1,label='$v$, Fröhlich'); ax[1].plot(T0[:,0],T0[:,2],'k:',lw=1)
ax[0].set_xlabel(r'$\alpha$'); ax[0].set_ylabel(r'$E$ ($\hbar\omega_0$, from band bottom)'); ax[0].legend(); ax[0].set_title(r'(a) ground-state energy, $\gamma=1$',fontsize=9)
ax[1].set_yscale('log'); ax[1].set_xlabel(r'$\alpha$'); ax[1].set_ylabel(r'$v$ (solid), $w$ (dashed) ($\omega_0$)'); ax[1].legend(fontsize=7); ax[1].set_title('(b) variational parameters',fontsize=9)
plt.tight_layout(); plt.savefig(OUT+'my_holstein.pdf'); print('ok')
