from fva import *; from style import *
fig,ax=plt.subplots(1,2,figsize=(6.6,2.6)); tau=np.logspace(-2,1.3,300)
for i,a in enumerate([1,3,7]):
    v,w,E=solve0(a,(3.2+a/2,3)); G=(w**2/v**2)*tau+(v**2-w**2)/v**3*(1-np.exp(-v*tau))
    ax[0].plot(tau,G,color=C[i],label=fr'$\alpha={a}$'); ax[0].plot(tau,tau,'k:',lw=0.8) if i==0 else None
    Kopt=a/(3*np.sqrt(np.pi))*np.exp(-tau)*G**-1.5; KF=2*(w*(v**2-w**2)/4)*np.exp(-w*tau)
    ax[1].plot(tau,Kopt,color=C[i],label=fr'$\alpha={a}$')
    ax[1].plot(tau,KF,'--',color=C[i],)
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel(r'$\omega_0\tau$'); ax[0].set_ylabel(r'$G(\tau)$ ($r_0^2$)'); ax[0].legend(); ax[0].set_title('(a) trial mean-square displacement',fontsize=9)
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_ylim(1e-6,1e4); ax[1].set_xlabel(r'$\omega_0\tau$'); ax[1].set_ylabel(r'retarded kernel $\Sigma(\tau)$'); ax[1].legend(fontsize=7); ax[1].set_title(r'(b) solid: $\alpha e^{-\tau}G^{-3/2}/3\sqrt{\pi}$; dashed: $2Ce^{-w\tau}$',fontsize=8)
plt.tight_layout(); plt.savefig(OUT+'my_kernel.pdf'); print('ok')
