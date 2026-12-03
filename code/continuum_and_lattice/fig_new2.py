import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
from style import *
OUT=ROOT+'/../figs/'
plt.rcParams.update({'axes.titlesize':9})
w=sys.argv[1:]
if 'niba' in w:
    from niba import rate, marcus
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.0)); J=0.1
    Ts=np.linspace(0.25,4,30)
    for k,Ep in enumerate([2.0,4.0,8.0]):
        Wq=np.array([rate(Ep,J,1/T) for T in Ts]); Wm=np.array([marcus(Ep,J,1/T) for T in Ts])
        ax[0].semilogy(1/Ts,Wq,color=C[k],label=rf'quantum, $E_p={Ep:g}\hbar\omega_0$'); ax[0].semilogy(1/Ts,Wm,'--',color=C[k],label='Marcus' if k==0 else None)
        ax[1].loglog(Ts,Wq/Ts,color=C[k],label=rf'$E_p={Ep:g}\hbar\omega_0$')
    ax[0].set_xlabel(r'$\hbar\omega_0/k_BT$'); ax[0].set_ylabel(r'hopping rate $W$ ($\omega_0$)'); ax[0].set_title(r'(a) nearest-neighbour rate, $J=0.1\hbar\omega_0$'); ax[0].legend(fontsize=6.5,loc='lower left')
    ax[0].set_ylim(1e-9,1e-2)
    from matplotlib.ticker import FixedLocator, NullLocator
    ax[1].xaxis.set_major_locator(FixedLocator([0.3,0.5,1,2,4])); ax[1].xaxis.set_minor_locator(NullLocator()); ax[1].set_xticklabels(['0.3','0.5','1','2','4'])
    ax[1].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[1].set_ylabel(r'$\mu_{\rm hop}=ea^2W/k_BT$ ($ea^2/\hbar$)'); ax[1].set_title('(b) hopping mobility, 1D'); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT+'niba.pdf'); print('niba ok')
if 'bip' in w:
    from bipol import solve_bip
    from fva import solve0
    d=np.load('bipscan.npy')
    al=np.linspace(6.6,12,14); dE0=[]; dE3=[]
    for a in al:
        Ep=solve0(a,(3.2+a/2,3))[2]
        dE0.append(solve_bip(a,0.0).fun-2*Ep); dE3.append(solve_bip(a,0.03).fun-2*Ep)
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
    ax[0].plot(al,dE0,'o-',ms=3,color=C[0],label=r'$\eta=0$'); ax[0].plot(al,dE3,'s-',ms=3,color=C[1],label=r'$\eta=0.03$'); ax[0].axhline(0,color='k',lw=0.6)
    ax[0].set_xlabel(r'$\alpha$'); ax[0].set_ylabel(r'$E_{\rm bip}-2E_{\rm pol}$ ($\hbar\omega_0$)'); ax[0].set_title('(a) bipolaron binding energy'); ax[0].legend(fontsize=7)
    m=np.isfinite(d[:,1])
    ax[1].fill_between(d[m,0],0,d[m,1],color=C[2],alpha=0.25,label='bipolaron bound')
    ax[1].plot(d[m,0],d[m,1],'o-',ms=3,color=C[2]); ax[1].set_xlim(6.4,12.2); ax[1].set_ylim(0,0.08)
    ax[1].set_xlabel(r'$\alpha$'); ax[1].set_ylabel(r'$\eta=\epsilon_\infty/\epsilon_0$'); ax[1].set_title(r'(b) stability boundary $\eta_c(\alpha)$'); ax[1].legend(fontsize=7,loc='upper left')
    plt.tight_layout(); plt.savefig(OUT+'bipolaron.pdf'); print('bip ok')
if 'mom' in w:
    b3=np.array([2,4,8,16,32,64.]); mu2=np.array([0.2433,0.3583,0.7113,1.2959,3.1605,7.0682]); mu3=np.array([0.1344,0.1895,0.3932,0.4772,1.1438,5.3892])
    dB=np.array([-0.06729,-0.04781,-0.04393,-0.03417,-0.03185,-0.02644]); dK=np.array([-0.06083,-0.04479,-0.04445,-0.0405,-0.04938,-0.05522])
    fig,ax=plt.subplots(1,2,figsize=(7.4,3.5))
    ax[0].semilogx(b3,dB,'o-',color=C[0],label=r'moment bound, $-\beta^{-1}\ln(1+\mu_2/2+\mu_3/6)$')
    ax[0].semilogx(b3,dK,'s--',color=C[1],label=r'2nd cumulant (not a bound), $-\kappa_2/2\beta$')
    c=np.polyfit(b3,mu2/2+mu3/6,1)[0]; bb=np.logspace(0.2,2.2,50); ax[0].semilogx(bb,-np.log(1+c*bb)/bb,'k:',lw=1,label=r'$-\ln(1+c\beta)/\beta$')
    ax[0].set_xlabel(r'$\beta\hbar\omega_0$'); ax[0].set_ylabel(r'correction to $F$ ($\hbar\omega_0$)'); ax[0].set_title(r'(a) beyond Jensen, $\alpha=3$'); ax[0].legend(fontsize=6.5,loc='upper center',bbox_to_anchor=(0.5,-0.2),frameon=False)
    ax[1].plot(b3,mu2,'o-',color=C[0],label=r'$\mu_2$'); ax[1].plot(b3,mu3,'s-',color=C[1],label=r'$\mu_3$')
    ax[1].set_xlabel(r'$\beta\hbar\omega_0$'); ax[1].set_ylabel('central moment of $\\Delta S$'); ax[1].set_title('(b) moments grow linearly in $\\beta$'); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT+'moment_bound.pdf'); print('mom ok')
if 'paths' in w:
    from fva import solve0
    rng=np.random.default_rng(11); beta=20.0; M=2000; tau=np.linspace(0,beta,M); K=600; n=np.arange(1,K+1); wn=2*np.pi*n/beta
    fig,ax=plt.subplots(1,3,figsize=(7.6,2.6),sharey=True)
    for k,(lab,a) in enumerate([('free (Brownian bridge)',None),(r'Feynman trial, $\alpha=3$',3.0),(r'Feynman trial, $\alpha=7$',7.0)]):
        if a is None: A=wn**2
        else:
            v,w_,_=solve0(a,(3.2+a/2,3)); A=wn**2*(wn**2+v**2)/(wn**2+w_**2)
        for s in range(3):
            z=(rng.standard_normal(K)+1j*rng.standard_normal(K))*np.sqrt(1/(2*beta*A))
            x=2*np.real(np.exp(-1j*np.outer(tau,wn))@z); ax[k].plot(tau,x-x[0],lw=0.8,color=C[s])
        ax[k].set_title(lab); ax[k].set_xlabel(r'$\omega_0\tau$')
    ax[0].set_ylabel(r'$x(\tau)-x(0)$ ($r_0$)')
    plt.tight_layout(); plt.savefig(OUT+'trial_paths.pdf'); print('paths ok')
