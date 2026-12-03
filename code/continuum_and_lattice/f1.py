from fva import *; from style import *
al=np.linspace(0.05,12,80); res=[]; x0=(3.1,2.95)
for a in al:
    v,w,E=solve0(a,x0); x0=(v,w); res.append((v,w,E,mass0(v,w,a)))
res=np.array(res); np.save('T0.npy',np.column_stack([al,res]))
v,w,E,M=res.T
fig,ax=plt.subplots(2,2,figsize=(6.6,4.8))
a=ax[0,0]; a.plot(al,-E/al,color=C[0],label='Feynman variational')
a.plot(al,1+al/81,'--',color=C[1],label=r'weak: $1+\alpha/81$')
s=al>5; a.plot(al[s],al[s]/(3*np.pi)+(3*np.log(2)+0.75)/al[s],':',color=C[2],label=r'strong: $\alpha/3\pi+2.83/\alpha$')
a.set_xlabel(r'$\alpha$'); a.set_ylabel(r'$-E/(\alpha\hbar\omega_0)$'); a.legend(); a.set_title('(a) ground-state energy',fontsize=9)
a=ax[0,1]; a.plot(al,v,color=C[0],label=r'$v$'); a.plot(al,w,color=C[1],label=r'$w$'); a.axhline(3,ls=':',c='gray'); a.axhline(1,ls=':',c='gray')
a.set_yscale('log'); a.set_xlabel(r'$\alpha$'); a.set_ylabel(r'frequency ($\omega_0$)'); a.legend(); a.set_title(r'(b) variational parameters',fontsize=9)
a=ax[1,0]; a.plot(al,M,color=C[0],label='Feynman mass'); a.plot(al,v**2/w**2,'--',color=C[1],label=r'$M_0=v^2/w^2$')
a.plot(al[al>6],202*(al[al>6]/10)**4,':',color=C[2],label=r'$202(\alpha/10)^4$'); a.plot(al[al<4],1+al[al<4]/6,':',color=C[3],label=r'$1+\alpha/6$')
a.set_yscale('log'); a.set_xlabel(r'$\alpha$'); a.set_ylabel(r'$M/m_0$'); a.legend(); a.set_title('(c) effective mass',fontsize=9)
a=ax[1,1]; R=np.sqrt(3*v/(2*(v**2-w**2))); a.plot(al,R,color=C[0],label=r'radius $R/r_0$'); a.plot(al,v**2-w**2,color=C[1],label=r'spring $\kappa/(m_0\omega_0^2)$')
a.set_yscale('log'); a.set_xlabel(r'$\alpha$'); a.legend(); a.set_title('(d) size and stiffness',fontsize=9)
plt.tight_layout(); plt.savefig(OUT+'../code/continuum_and_lattice/my_T0_legacy.pdf')  # superseded by benchmarks/continuum.py; print('ok', v[-1],w[-1],E[-1],M[-1])
