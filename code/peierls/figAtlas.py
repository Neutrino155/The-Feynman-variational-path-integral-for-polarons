import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from scipy.special import ive
from tl import Wp
which=sys.argv[1:]
def lx(ax,t):
    ax.set_xscale('log'); ax.set_xticks(t); ax.set_xticklabels([f'{x:g}' for x in t]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
if 'map' in which:
    D=pickle.load(open('atlasA.pkl','rb')); AL=D['AL']; TT=D['TT']; d=D['d']
    M=np.array([[d[(a,T)]['mu'] for T in TT] for a in AL]); CF=np.array([[d[(a,T)]['coh']/d[(a,T)]['mu'] for T in TT] for a in AL])
    fig,ax=plt.subplots(2,2,figsize=(7.2,5.6))
    X,Y=np.meshgrid(TT,AL)
    pc=ax[0,0].pcolormesh(X,Y,np.log10(M),shading='gouraud',cmap='viridis'); plt.colorbar(pc,ax=ax[0,0],label=r'$\log_{10}\mu$ ($ea^2/\hbar$)')
    ax[0,0].contour(X,Y,np.log10(M),levels=np.arange(-3,6,1),colors='w',linewidths=0.5,alpha=0.8)
    ax[0,0].set_xscale('log'); ax[0,0].set_yscale('log'); ax[0,0].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[0,0].set_ylabel(r'$\alpha_H$'); ax[0,0].set_title('(a) mobility',fontsize=8)
    pc=ax[0,1].pcolormesh(X,Y,CF,shading='gouraud',cmap='magma',vmin=0,vmax=1); plt.colorbar(pc,ax=ax[0,1],label='coherent fraction')
    ax[0,1].contour(X,Y,CF,levels=[0.5],colors='w',linewidths=0.8)
    ax[0,1].set_xscale('log'); ax[0,1].set_yscale('log'); ax[0,1].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[0,1].set_ylabel(r'$\alpha_H$'); ax[0,1].set_title(r'(b) $\mu_{\rm coh}/\mu$ (white: 1/2)',fontsize=8)
    sel=[0,6,11,15,18,21,24,29]
    for j,i in enumerate(sel): ax[1,0].loglog(TT,M[i],'-',lw=1.3,color=plt.cm.viridis(j/len(sel)),label=rf'$\alpha_H={AL[i]:.2g}$')
    ax[1,0].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[1,0].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[1,0].legend(fontsize=5.5,ncol=2); ax[1,0].set_title(r'(c) $\mu(T)$ at fixed coupling',fontsize=8)
    selT=[0,6,12,17,22,29]
    for j,i in enumerate(selT): ax[1,1].loglog(AL,M[:,i],'-',lw=1.3,color=plt.cm.plasma(j/len(selT)),label=rf'$k_BT={TT[i]:.2g}$')
    ax[1,1].set_xlabel(r'$\alpha_H$'); ax[1,1].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[1,1].legend(fontsize=5.5,ncol=2,loc='lower left'); ax[1,1].set_title(r'(d) $\mu(\alpha_H)$ at fixed temperature',fontsize=8)
    plt.tight_layout(); plt.savefig('atlas_map.pdf'); print('map ok')
if 'opt' in which:
    D=pickle.load(open('atlasA.pkl','rb')); AL=D['AL']; TT=D['TT']; d=D['d']
    S=pickle.load(open('atlasS.pkl','rb')); B=pickle.load(open('atlasB.pkl','rb'))
    fig,ax=plt.subplots(1,3,figsize=(7.4,2.5))
    for j,i in enumerate([0,5,10,14]):
        T=TT[i]; chif=2*ive(1,2/T)/ive(0,2/T)
        ax[0].semilogy(AL,[chif/d[(a,T)]['chic'] for a in AL],'-',lw=1.3,color=plt.cm.plasma(j/4),label=rf"$k_BT={T:.2g}$")
    lx(ax[0],[0.05,0.1,0.5,1,4]); ax[0].set_xlabel(r'$\alpha_H$'); ax[0].set_ylabel(r'$m^*_{\rm opt}/m=\chi_{\rm free}/\chi_{\rm coh}$'); ax[0].legend(fontsize=5.5); ax[0].set_title('(a) optical mass enhancement',fontsize=8); ax[0].set_ylim(0.9,None)
    GG=B['GG']; b=B['d']
    for j,(a,T) in enumerate([(0.5,1.0),(1.0,0.5),(1.0,1.0),(1.0,2.0),(2.0,1.0)]):
        ax[1].loglog(GG,[b[(a,T,g)] for g in GG],'-',lw=1.3,color=C[j],label=rf'$\alpha_H={a:g}$, $k_BT={T:g}$')
    ax[1].set_xlabel(r'$\gamma=\hbar\omega_0/J$'); ax[1].set_ylabel(r'$\mu$ ($ea^2/J\hbar$ units of $a^2/\hbar$)' if False else r'$\mu$ ($ea^2/\hbar$)'); ax[1].legend(fontsize=5.5); ax[1].set_title('(b) adiabaticity',fontsize=8); lx(ax[1],[0.2,0.5,1,2,5])
    from scipy.ndimage import uniform_filter1d
    for j,(a,T) in enumerate([(0.1,1.0),(1.0,0.2),(1.0,1.0),(1.0,5.0),(2.5,1.0),(2.5,5.0)]):
        if (a,T) not in S or S[(a,T)]['res'] is None: continue
        y=uniform_filter1d(S[(a,T)]['res'],max(1,int(1.0/(Wp[1]-Wp[0])))); m=Wp<20
        ax[2].semilogy(Wp[m],y[m],'-',lw=1.1,color=C[j],label=rf'$\alpha_H={a:g}$, $k_BT={T:g}$')
    ax[2].set_xlabel(r'$\Omega/\omega_0$'); ax[2].set_ylabel(r'Re$\,\sigma(\Omega)$'); ax[2].set_ylim(1e-4,None); ax[2].legend(fontsize=5.5); ax[2].set_title(r'(c) optical conductivity',fontsize=8)
    plt.tight_layout(); plt.savefig('atlas_opt.pdf'); print('opt ok')
if 'stat' in which:
    Cd=pickle.load(open('atlasC.pkl','rb')); AC=Cd['AC']; c=Cd['d']; FT=pickle.load(open('atlasF.pkl','rb'))
    for gam in [0.25,0.5,1.0,2.0,4.0]:
        J=1/gam; lk=np.linspace(np.log(J)-14,np.log(J)+0.5,4000); k=np.exp(lk)
        for a in AC:
            e=-2*k*(1+np.log(J/k))-2*a*J/np.sqrt(1+4*k)+2*J; i=np.argmin(e); c[(gam,a)]['E1']=e[i]; c[(gam,a)]['kap']=k[i]/J
    fig,ax=plt.subplots(2,3,figsize=(7.4,4.8))
    for j,gam in enumerate([0.25,0.5,1.0,2.0,4.0]):
        if (gam,AC[0]) not in c: continue
        Ep=lambda a: 2*a/gam
        if gam==0.25: xs=list(AC); ys=[c[(gam,a)]['E2'] if c[(gam,a)]['E2']<=c[(gam,a)]['E1']+1e-6 else np.nan for a in AC]
        else:
            xs=list(Cd['AM']); E1i=lambda a: np.interp(a,AC,[c[(gam,b)]['E1'] for b in AC]); ys=[c.get(('mem',gam,a),np.nan) for a in xs]; ys=[y if y<=E1i(a)+1e-6 else np.nan for a,y in zip(xs,ys)]
        ok=np.isfinite(ys); ax[0,0].plot(np.array(xs)[ok],np.array(ys)[ok]/np.array([Ep(a) for a in np.array(xs)[ok]]),'-',lw=1.3,color=C[j],label=rf'$\gamma={gam:g}$')
        ax[0,0].plot(AC,[c[(gam,a)]['E1']/Ep(a) for a in AC],'--',lw=0.8,color=C[j])
        ax[0,1].semilogy(AC,[c[(gam,a)]['kap'] for a in AC],'-',lw=1.3,color=C[j],label=rf'$\gamma={gam:g}$')
    ax[0,0].set_xlabel(r'$\alpha_H$'); ax[0,0].set_ylabel(r'$(E_0+2J)/E_p$'); ax[0,0].legend(fontsize=6); ax[0,0].set_title('(a) ground-state energy',fontsize=8)
    ax[0,1].set_xlabel(r'$\alpha_H$'); ax[0,1].set_ylabel(r'$\kappa^\star/J$'); ax[0,1].set_ylim(1e-4,1.5); ax[0,1].set_title('(b) renormalised hopping rate',fontsize=8)
    try:
        MM=pickle.load(open('atlasM.pkl','rb')); aa=sorted(MM); ax[0,2].semilogy(aa,[MM[a]/0.5 for a in aa],'-',lw=1.4,color=C[0])
    except Exception: pass
    ax[0,2].set_xlabel(r'$\alpha_H$'); ax[0,2].set_ylabel(r'$m^*/m$'); ax[0,2].set_title(r'(c) polaron mass ($\gamma=1$)',fontsize=8)
    Ts=np.geomspace(0.05,10,40)
    for j,a in enumerate([0.25,0.5,1.0,2.0,4.0]):
        F=np.array([FT[(a,T)]['F'] for T in Ts]); ch=np.array([FT[(a,T)]['chi0'] for T in Ts]); fg=np.array([FT[(a,T)]['f'] for T in Ts])
        ax[1,0].semilogx(Ts,F,'-',lw=1.3,color=C[j],label=rf'$\alpha_H={a:g}$')
        ax[1,1].semilogx(Ts,ch,'-',lw=1.3,color=C[j]); ax[1,2].semilogx(Ts,fg,'-',lw=1.3,color=C[j])
    Tf=np.geomspace(0.05,10,200); Ff=-Tf*np.log(ive(0,2/Tf))-2
    ax[1,0].semilogx(Tf,Ff,'k:',lw=1,label='free band')
    ax[1,1].semilogx(Tf,2*ive(1,2/Tf)/ive(0,2/Tf),'k:',lw=1)
    for k,(yl,tt) in enumerate([(r'$F$ (carrier, $\hbar\omega_0$)','(d) free energy'),(r'$\chi_0=-\langle H_{\rm kin}\rangle$','(e) kinetic energy'),(r'$f/g$','(f) retarded dressing')]):
        ax[1,k].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[1,k].set_ylabel(yl); ax[1,k].set_title(tt,fontsize=8)
    ax[1,0].legend(fontsize=6)
    plt.tight_layout(); plt.savefig('atlas_stat.pdf'); print('stat ok')
if 'peierls' in which:
    P=pickle.load(open('atlasP.pkl','rb'))
    fig,ax0=plt.subplots(1,3,figsize=(7.4,2.7)); ax=[None]+list(ax0)
    gg=np.linspace(0,1,26)
    for j,(a,T) in enumerate([(0.25,0.5),(0.25,1.0),(0.25,2.0),(1.0,0.5),(1.0,1.0),(1.0,2.0)]):
        ax[1].semilogy(gg,[P[('g',a,T,g)] for g in gg],'-' if a==0.25 else '--',lw=1.2,color=C[j%3],label=rf'$\alpha_H={a:g}$, $k_BT={T:g}$')
    ax[1].set_xlabel(r'$g_P$'); ax[1].set_ylabel(r'$\mu$'); ax[1].legend(fontsize=4.8,loc='upper left'); ax[1].set_title('(a) Peierls coupling',fontsize=8)
    ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[1].set_yticks([0.3,0.5,1,2,5]); ax[1].set_yticklabels(['0.3','0.5','1','2','5'])
    ww=np.geomspace(0.1,3,25)
    for j,(a,g,T) in enumerate([(0.25,0.4,0.5),(0.25,0.8,0.5),(0.25,0.8,1.0),(1.0,0.8,0.5),(1.0,0.8,1.0)]):
        ax[2].loglog(ww,[P[('w',a,g,T,w)] for w in ww],'-',lw=1.2,color=C[j],label=rf'$\alpha_H={a:g}$, $g_P={g:g}$, $T={T:g}$')
    ax[2].set_xlabel(r'$\omega_P/\omega_H$'); ax[2].set_ylabel(r'$\mu$'); ax[2].legend(fontsize=4.8,loc='lower left'); ax[2].set_title('(b) bond-mode frequency',fontsize=8)
    Tt=np.geomspace(0.1,10,30)
    for j,(a,g) in enumerate([(0.0,0.4),(0.0,0.8),(0.25,0.0),(0.25,0.8),(1.0,0.0),(1.0,0.8)]):
        if ('T',a,g,Tt[0]) not in P: continue
        ax[3].loglog(Tt,[P[('T',a,g,T)] for T in Tt],'-' if g>0 else ':',lw=1.2,color=C[j//2],label=rf'$\alpha_H={a:g}$, $g_P={g:g}$')
    ax[3].set_xlabel(r'$k_BT/\hbar\omega_H$'); ax[3].set_ylabel(r'$\mu$'); ax[3].legend(fontsize=4.8,loc='upper right'); ax[3].set_title('(c) temperature',fontsize=8)
    plt.tight_layout(); plt.savefig('atlas_peierls.pdf'); print('peierls ok')
