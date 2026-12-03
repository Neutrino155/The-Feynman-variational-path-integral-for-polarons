from fva import *; from style import *
alphas=[1,2,3,4,5]; W=np.linspace(0.02,30,5000); out={}
for a in alphas:
    v,w,_=solve0(a,(3.2+a/2,3))
    v,w,_=solveT(a,10.0,(v,w)); S=Sigma_direct(W,v,w,10.0,[(a,1.0)],Tmax=1200,dt=0.008)
    Gam=-S.imag; sig=Gam/((W-S.real)**2+Gam**2)
    out[a]=(v,w,S,sig); print(a,'v',v,'fsum incoherent',(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(sig,W),' Drude weight pi/2*m0/M(Feyn)=',np.pi/2/mass0(v,w,a))
np.save('spectra.npy',out,allow_pickle=True)
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))
for i,a in enumerate(alphas):
    v,w,S,sig=out[a]
    ax[0].plot(W,-S.imag,color=C[i],label=fr'$\alpha={a}$ ($v={v:.2f}$)')
    ax[1].plot(W,sig/a,color=C[i],label=fr'$\alpha={a}$')
    if a==5:
        for n in range(0,4): ax[1].axvline(1+n*v,color=C[i],ls=':',lw=0.7)
        for n in range(0,6): ax[0].axvline(1+n*v,color=C[i],ls=':',lw=0.7)
ax[0].set_xlabel(r'$\Omega/\omega_0$'); ax[0].set_ylabel(r'$-\mathrm{Im}\,\Sigma(\Omega)$ ($\omega_0$)'); ax[0].legend(); ax[0].set_title(r'(a) memory function, $k_BT=0.1\hbar\omega_0$',fontsize=9)
ax[1].set_xlabel(r'$\Omega/\omega_0$'); ax[1].set_ylabel(r'$\mathrm{Re}\,\sigma(\Omega)/\alpha$ ($e^2/m_0\omega_0$)'); ax[1].set_title(r'(b) optical conductivity; dotted: $\Omega=1+nv$ ($\alpha=5$)',fontsize=9); ax[1].legend()
ax[1].set_xlim(0,30)
plt.tight_layout(); plt.savefig(OUT+'my_spectra.pdf')
ax[1].set_xlim(0.5,20); m=max((out[a][3][W>1.2]/a).max() for a in alphas); ax[1].set_ylim(0,1.1*m)
ax[0].set_ylim(0,None); plt.tight_layout(); plt.savefig(OUT+'my_spectra.pdf')
