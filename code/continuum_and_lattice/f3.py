from fva import *; from style import *
Ts=np.logspace(-0.9,1.3,36); alphas=[1,2.5,4,6]; out={}
for a in alphas:
    rows=[]; x0=solve0(a,(3.2+a/2,3))[:2]
    for T in Ts:
        b=1/T; v,w,_=solveT(a,b,x0); x0=(v,w)
        mu=mu_contour(v,w,b,[(a,1.0)],X=max(200,8*b),dx=0.004)
        R=(v**2-w**2)/(w**2*v); lowT=3/(4*a*b)*(w/v)**3*np.exp(R)*np.exp(b)
        rows.append((v,w,mu,lowT))
    out[a]=np.array(rows)
np.save('mobility.npy',out,allow_pickle=True)
fig,ax=plt.subplots(1,1,figsize=(4.2,3.1))
for i,a in enumerate(alphas):
    v,w,mu,lt=out[a].T
    ax.plot(Ts,mu,color=C[i],label=fr'$\alpha={a}$'); ax.plot(Ts[Ts<0.5],lt[Ts<0.5],':',color=C[i])
ax.plot(Ts[Ts>4],3*np.sqrt(np.pi)/(8*1.0)*Ts[Ts>4]**-0.5*1.0,'--',color='gray',lw=0.9,label=r'$\propto T^{-1/2}$ ($\alpha=1$, $v{=}w$)')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$k_BT/\hbar\omega_0$'); ax.set_ylabel(r'$\mu$ ($e/m_0\omega_0$)')
ax.legend(); ax.set_ylim(1e-2,1e4); plt.tight_layout(); plt.savefig(OUT+'../code/continuum_and_lattice/my_mobility_legacy.pdf')  # superseded by benchmarks/continuum.py
for a in alphas: print(a, out[a][[0,10,20,30,35],2])
