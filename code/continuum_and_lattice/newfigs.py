import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
from style import *
from scipy.special import expi, ive
OUT=ROOT+'/../figs/'
plt.rcParams.update({'axes.titlesize':9})
which=sys.argv[1:]

if 'ed' in which:
    ed=np.load('ed1d.npy'); ms=np.load('memscan1d.npy')
    a=ms[:,0]; E1=ms[:,1]; E2=ms[:,2]; Eex=ed[:,1]; err=np.abs(ed[:,1]-ed[:,2])
    g2=2*a; pt=np.array([-gg*np.mean(1/(1+2*(1-np.cos(2*np.pi*(np.arange(4000)+0.5)/4000)))) for gg in g2])
    aa=np.linspace(1.2,4.2,80); gg=2*aa
    sc=-gg-2*np.exp(-gg)-2*np.exp(-2*gg)*(expi(2*gg)-np.euler_gamma-np.log(2*gg))+2
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.1))
    ax[0].plot(a,pt/a,'--',color=C[2],label='2nd-order PT')
    ax[0].plot(aa,sc/aa,':',color=C[3],lw=1.8,label='strong-coupling PT')
    ax[0].plot(a,E1/a,'o-',ms=3.5,color=C[0],label='renormalised walk')
    ax[0].plot(a,E2/a,'s-',ms=3.5,color=C[1],label='memory walk')
    ax[0].plot(a,Eex/a,'k*',ms=7,label='exact diagonalisation')
    ax[0].set_xlabel(r'$\alpha_H$'); ax[0].set_ylabel(r'$(E+2J)/\alpha_H$ ($\hbar\omega_0$)'); ax[0].set_ylim(-1.65,-0.85)
    ax[0].set_title('(a) ground-state energy, 1D, $\\gamma=1$'); ax[0].legend(loc='lower left',fontsize=7)
    ax[1].semilogy(a,(E1-Eex)/np.abs(Eex),'o-',ms=3.5,color=C[0],label='renormalised walk')
    ax[1].semilogy(a,(E2-Eex)/np.abs(Eex),'s-',ms=3.5,color=C[1],label='memory walk')
    ax[1].semilogy(a,err/np.abs(Eex),'k:',label='ED size/cut-off spread')
    ax[1].set_xlabel(r'$\alpha_H$'); ax[1].set_ylabel(r'$(E_{\rm trial}-E_{\rm ED})/|E_{\rm ED}|$')
    ax[1].set_title('(b) relative error of the bounds'); ax[1].legend(loc='lower right',fontsize=7)
    plt.tight_layout(); plt.savefig(OUT+'lat_ed.pdf'); print('ed ok')

if 'params' in which:
    ms=np.load('memscan1d.npy'); a=ms[:,0]
    fig,ax=plt.subplots(1,1,figsize=(5.4,3.6))
    lab=[r'$\lambda_0$ (out)',r'$\lambda_b$ (back)',r'$\lambda_f$ (forward)',r'$\kappa$ (forget)']
    for i in range(4):
        y=np.maximum(ms[:,4+i],1e-3); ax.semilogy(a,y,'o-',ms=3.5,color=C[i],label=lab[i])
    ax.semilogy(a,ms[:,3],'k--',label=r"renormalised walk $J'$")
    ax.axhline(1,color='gray',lw=0.6)
    ax.set_xlabel(r'$\alpha_H$'); ax.set_ylabel(r'rate (units of $J=\omega_0$)'); ax.set_ylim(5e-4,40)
    ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=3,frameon=False); ax.set_title(r'optimal memory-walk rates, 1D, $\gamma=1$ ($\kappa$ floored at $10^{-3}$)',fontsize=8)
    plt.tight_layout(); plt.savefig(OUT+'lat_params.pdf'); print('params ok')

if 'mc' in which:
    from mc_mem import simulate
    import lattice
    d=np.load('mc_mem.npy',allow_pickle=True).item()
    p=(0.454,1.3419,0.5855,1.113); Jp=0.63958*0+0.6396
    rng=np.random.default_rng(7)
    t,Xm=simulate(*p,Ttot=60,dt=0.01); t2,Xr=simulate(Jp,Jp,Jp,1.0,Ttot=60,dt=0.01)
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
    ax[0].step(t2,Xr+0.0,where='post',color=C[0],lw=1.1,label=r"renormalised walk ($J'=0.64J$)")
    ax[0].step(t,Xm,where='post',color=C[1],lw=1.1,label='memory walk')
    ax[0].set_xlabel(r'$\omega_0\tau$'); ax[0].set_ylabel('site $X(\\tau)$'); ax[0].set_title('(a) sample paths, $\\alpha_H=1.5$')
    ax[0].legend(fontsize=7,loc='upper left')
    u=d['u']; pr=(ive(0,2*Jp*u))
    t3,X3=simulate(Jp,Jp,Jp,1.0,Ttot=2e5,dt=0.05); lags=np.arange(0,201,4); pre=[np.mean(X3[l:]==X3[:len(X3)-l]) for l in lags]
    ax[1].plot(u,d['pa'],color=C[1],label='memory walk: tilted generator')
    ax[1].plot(u[::2],d['pe'][::2],'o',ms=3.5,mfc='none',color=C[1],label='memory walk: Monte Carlo')
    ax[1].plot(u,pr,color=C[0],label=r'renormalised: $e^{-2J^\prime u}I_0(2J^\prime u)$')
    ax[1].plot(u[::2],np.array(pre)[::2],'s',ms=3.5,mfc='none',color=C[0],label='renormalised: Monte Carlo')
    ax[1].set_xlabel(r'$\omega_0 u$'); ax[1].set_ylabel(r'return probability $p(u)$'); ax[1].set_title('(b) return probability')
    ax[1].legend(fontsize=7,loc='upper right')
    plt.tight_layout(); plt.savefig(OUT+'lat_mc.pdf'); print('mc ok')

if 'land' in which:
    out=np.load('land.npy',allow_pickle=True).item()
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.8))
    ws,vs,Z,(vm,wm,Em)=out['F']
    V,W=np.meshgrid(vs,ws); lv=Em+np.array([0.01,0.04,0.1,0.2,0.35,0.55,0.8,1.1,1.5,2,2.7,3.5])
    cs=ax[0].contour(V,W,Z,levels=lv,cmap='viridis',linewidths=1.0)
    ax[0].plot(vm,wm,'r*',ms=10,label=f'minimum: $E={Em:.3f}$')
    ax[0].plot(vs,vs,'k--',lw=0.8,label='$v=w$ (free electron)')
    ax[0].set_xlim(2,12); ax[0].set_ylim(0.6,4)
    ax[0].set_xlabel('$v$'); ax[0].set_ylabel('$w$'); ax[0].set_title(r'(a) Fröhlich, $\alpha=7$, $T=0$'); ax[0].legend(fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=1,frameon=False)
    ws,vs,Z,mins,a=out['H']; V,W=np.meshgrid(vs,ws); E0m=min(m[2] for m in mins)
    lv=E0m+np.array([0.0005,0.002,0.005,0.01,0.02,0.04,0.08,0.15,0.3])
    ax[1].contour(V,W,Z,levels=lv,cmap='viridis',linewidths=1.0)
    for m,c,l in zip(mins,['r','m'],['large-polaron minimum','small-polaron minimum']):
        ax[1].plot(m[0],m[1],'*',color=c,ms=10,label=f'{l} ($F={m[2]:.4f}$)')
    ax[1].set_xlabel('$v$'); ax[1].set_ylabel('$w$'); ax[1].set_title(rf'(b) parabolic Holstein 3D, $\alpha_H={a}$')
    ax[1].legend(fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=1,frameon=False)
    plt.tight_layout(); plt.savefig(OUT+'landscape.pdf'); print('land ok')

if 'mass' in which:
    out=np.load('thermmass.npy',allow_pickle=True).item()
    fig,ax=plt.subplots(1,1,figsize=(4.8,3.2))
    for i,a in enumerate([1,3,5]):
        T,M0,M1,_=out[a].T
        ax.plot(T,M1,'o-',ms=3,color=C[i],label=rf'$\alpha={a}$: impedance $1-{{\rm Re}}\Sigma/\Omega$')
        ax.plot(T,M0,'--',color=C[i],label=rf'$\alpha={a}$: trial $v^2/w^2$')
    ax.axhline(0,color='k',lw=0.6); ax.axhline(1,color='gray',lw=0.6,ls=':')
    ax.set_xscale('log'); ax.set_xlabel(r'$k_BT/\hbar\omega_0$'); ax.set_ylabel(r'$M/m_0$')
    ax.legend(fontsize=6.5,loc='center left',bbox_to_anchor=(1.01,0.5)); ax.set_title('low-frequency (impedance) mass vs trial mass')
    plt.tight_layout(); plt.savefig(OUT+'thermmass.pdf'); print('mass ok')

if 'dsg' in which:
    from fva import solve0, Sigma_direct
    from scipy.special import gamma as Gm
    from math import factorial
    def dfact(k):
        r=1
        while k>1: r*=k; k-=2
        return r
    def Gam_DSG(Om,v,w,a,N=12):
        R=(v*v-w*w)/(w*w*v); s=0
        for n in range(N):
            k=Om-1-n*v
            if k>0: s+=dfact(2*n+1)/(2**n*factorial(n))*R**n*k**(n+0.5)*np.exp(-R*k)/Gm(n+1.5)
        return a*np.sqrt(np.pi)/(3*Om)*(v/w)**3*s
    fig,ax=plt.subplots(1,1,figsize=(4.8,3.2))
    for i,a in enumerate([1,3,5]):
        v,w,_=solve0(a,(3.2+a/2,3)); W=np.linspace(0.05,25,600); Wn=np.linspace(0.5,25,40)
        ax.plot(W,[Gam_DSG(O,v,w,a) for O in W],color=C[i],label=rf'$\alpha={a}$: DSG series')
        S=Sigma_direct(Wn,v,w,np.inf,[(a,1.0)],Tmax=3000,dt=0.004,eta=0.0005)
        ax.plot(Wn,-S.imag,'o',mfc='none',ms=4,color=C[i],label=rf'$\alpha={a}$: direct integral')
    ax.set_xlabel(r'$\Omega/\omega_0$'); ax.set_ylabel(r'$\Gamma(\Omega)=-{\rm Im}\,\Sigma$'); ax.set_yscale('log'); ax.set_ylim(1e-2,30)
    ax.legend(fontsize=6.5,loc='center left',bbox_to_anchor=(1.01,0.5)); ax.set_title(r'zero-temperature memory function')
    plt.tight_layout(); plt.savefig(OUT+'dsg_check.pdf'); print('dsg ok')

if 'multiN' in which:
    m=np.load('multiN.npy'); a=m[:,0]
    fig,ax=plt.subplots(1,1,figsize=(5.6,3.2))
    for k,(lab,col,ls) in enumerate([('$w_1$',C[0],'-'),('$w_2$',C[1],'-'),('$v_1$',C[0],'--'),('$v_2$',C[1],'--')]):
        ax.semilogy(a,m[:,3+k],ls,color=col,marker='o',ms=3,label=lab+' ($N=2$)')
    ax.semilogy(a,m[:,7],'k:',label='$v$ ($N=1$)'); ax.semilogy(a,m[:,8],'k-.',label='$w$ ($N=1$)')
    ax.set_xlabel(r'$\alpha$'); ax.set_ylabel(r'frequency ($\omega_0$)'); ax.set_title('optimal parameters with two fictitious particles, $T=0$')
    ax.legend(fontsize=7,loc='center left',bbox_to_anchor=(1.01,0.5))
    plt.tight_layout(); plt.savefig(OUT+'multiN2.pdf'); print('multiN ok')
