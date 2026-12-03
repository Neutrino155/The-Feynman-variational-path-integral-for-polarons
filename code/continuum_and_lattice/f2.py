from fva import *; from style import *
Ts=np.logspace(-1.3,1,40); alphas=[1,3,6,9]; out={}
for a in alphas:
    rows=[]; x0=solve0(a,(3.2+a/2,3))[:2]
    for T in Ts:
        v,w,F_=solveT(a,1/T,x0); x0=(v,w); rows.append((v,w,F_))
    out[a]=np.array(rows)
np.save('thermal.npy',out,allow_pickle=True)
fig,ax=plt.subplots(1,3,figsize=(7.0,2.5))
for i,a in enumerate(alphas):
    v,w,F_=out[a].T
    ax[0].plot(Ts,F_,color=C[i],label=fr'$\alpha={a}$')
    ax[1].plot(Ts,v,color=C[i],label=fr'$v$, $\alpha={a}$'); ax[1].plot(Ts,w,'--',color=C[i])
    ax[2].plot(Ts,v**2/w**2,color=C[i],label=fr'$\alpha={a}$')
for a_ in ax: a_.set_xscale('log'); a_.set_xlabel(r'$k_BT/\hbar\omega_0$')
ax[0].set_ylabel(r'polaronic $F$ ($\hbar\omega_0$)'); ax[0].set_title('(a) free energy',fontsize=9); ax[0].legend()
ax[1].set_yscale('log'); ax[1].set_ylabel(r'$v$ (solid), $w$ (dashed) ($\omega_0$)'); ax[1].set_title('(b) parameters',fontsize=9)
ax[2].set_yscale('log'); ax[2].set_ylabel(r'$M_0/m_0=v^2/w^2$'); ax[2].set_title('(c) trial mass',fontsize=9); ax[2].legend()
plt.tight_layout(); plt.savefig(OUT+'my_thermal.pdf'); print('ok')
