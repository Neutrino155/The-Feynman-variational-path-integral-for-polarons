from fva import *; from style import *
hbar=1.054571817e-34; kB=1.380649e-23; e=1.602176634e-19; me=9.1093837e-31
fj=np.array([4.02,3.89,3.53,2.76,2.44,2.25,2.08,2.03,1.57,1.02,1.00,0.997,0.920,0.801,0.574]); aj=np.array([0.0340,0.00285,0.0308,0.0228,0.336,0.465,0.505,0.142,0.161,0.162,0.0912,0.141,0.182,0.0395,0.349])
fref=1.62; w0=2*np.pi*fref*1e12; conv=e/(0.12*me*w0)*1e4
modes=[(a,f/fref) for a,f in zip(aj,fj)]; single=[(aj.sum(),1.0)]
R=np.load('mapi.npy',allow_pickle=True).item()['e']; rows=R['rows']
nu=np.linspace(0.02,6,1500); W=nu/fref
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))
Ts=rows[:,0]; m=Ts>=20
ax[0].plot(Ts[m],rows[m,4],'o-',ms=3,color=C[0],label='electron, one mode (1.62 THz)')
ax[0].plot(Ts[m],rows[m,8],'s--',ms=3,color=C[0],label='electron, 15 modes')
H=np.load('mapi.npy',allow_pickle=True).item()['h']['rows']
ax[0].plot(Ts[m],H[m,4],'o-',ms=3,color=C[1],label='hole, one mode')
ax[0].plot(Ts[m],H[m,8],'s--',ms=3,color=C[1],label='hole, 15 modes')
ax[0].set_yscale('log'); ax[0].set_xlabel('T (K)'); ax[0].set_ylabel(r'$\mu$ (cm$^2$V$^{-1}$s$^{-1}$)'); ax[0].legend(); ax[0].set_title(r'(a) MAPbI$_3$ DC mobility',fontsize=9)
for j,T in enumerate([300,40]):
    i=np.argmin(abs(Ts-T)); b=hbar*w0/(kB*T)
    for k,(md,vv,ww,ls) in enumerate([(single,rows[i,1],rows[i,2],'-'),(modes,rows[i,5],rows[i,6],'--')]):
        S=Sigma_direct(W,vv/fref,ww/fref,b,md,Tmax=400,dt=0.004)
        g=-S.imag; sig=g/((W-S.real)**2+g**2)
        ax[1].plot(nu,sig*conv,ls,color=C[2*j],label=f'{T} K, '+('one mode' if k==0 else '15 modes'))
ax[1].set_xlabel(r'$\nu$ (THz)'); ax[1].set_ylabel(r'Re $\mu(\nu)$ (cm$^2$V$^{-1}$s$^{-1}$)'); ax[1].set_yscale('log'); ax[1].legend(); ax[1].set_title('(b) electron, frequency-dependent mobility',fontsize=9)
ax[1].set_ylim(80,900)
for f in fj[[4,5,6,14]]: ax[1].axvline(f,color='gray',lw=0.5,ls=':')
plt.tight_layout(); plt.savefig(OUT+'my_mapi.pdf'); print('ok')
