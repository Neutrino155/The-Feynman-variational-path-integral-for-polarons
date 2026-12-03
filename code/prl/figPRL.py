import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
P=ROOT+'/peierls/'; O=ROOT+'/../figs/'; Dd=ROOT+'/prl/'
which=sys.argv[1:]
if 'bench' in which:
    ed=np.load(Dd+'ed1d.npy'); gs=np.load(Dd+'dense_gs.npy'); aE,Eex=ed[:,0],ed[:,1]; aa,E1,E2=gs[:,0],gs[:,1],gs[:,2]
    b=pickle.load(open(P+'benchRet2.pkl','rb'))
    fig,ax=plt.subplots(1,2,figsize=(7.0,2.55))
    ax[0].plot(aa,E1/aa,'--',color=C[0],lw=1.2,label='renormalised walk')
    ax[0].plot(aa,E2/aa,'-',color=C[1],lw=1.6,label='memory walk')
    ax[0].plot(aE,Eex/aE,'k*',ms=6,label='exact diagonalisation')
    ax[0].set_xlabel(r'$\alpha_H$'); ax[0].set_ylabel(r'$(E_0+2J)/\alpha_H$ ($\hbar\omega_0$)'); ax[0].set_xlim(0,4.25); ax[0].set_ylim(-1.65,-0.85)
    ax[0].legend(fontsize=6.3,loc='lower left'); ax[0].set_title('(a) ground-state energy',fontsize=8)
    ins=ax[0].inset_axes([0.6,0.54,0.37,0.33])
    r1=(np.interp(aE,aa,E1)-Eex)/np.abs(Eex); r2=(np.interp(aE,aa,E2)-Eex)/np.abs(Eex)
    ins.semilogy(aE,np.maximum(r1,1e-5),'o--',ms=2,lw=0.8,color=C[0]); ins.semilogy(aE,np.maximum(r2,1e-5),'s-',ms=2,lw=0.9,color=C[1])
    ins.set_ylim(1e-4,0.3); ins.tick_params(labelsize=5); ins.set_title('relative error',fontsize=6,pad=1)
    keys=[(a,T) for a in (0.25,1.0,2.0) for T in (0.5,1.0,2.0)]; x=np.arange(len(keys))
    ax[1].bar(x-0.19,[100*b[k]['gb'] for k in keys],0.38,color=C[3],label='static dressing')
    ax[1].bar(x+0.19,[100*b[k]['ret'] for k in keys],0.38,color=C[1],label='retarded dressing')
    ax[1].set_xticks(x); ax[1].set_xticklabels([f'{T:g}' for a,T in keys],fontsize=6.5)
    for i,a in enumerate((0.25,1.0,2.0)):
        ax[1].text(3*i+1,14.2,rf'$\alpha_H={a:g}$',ha='center',fontsize=7)
        if i: ax[1].axvline(3*i-0.5,color='gray',lw=0.5,ls=':')
    ax[1].set_ylim(0,18); ax[1].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[1].set_ylabel(r'max. deviation of $W(\tau)$ (\%)')
    ax[1].legend(fontsize=6.3,loc='upper center',ncol=2,frameon=False); ax[1].set_title(r'(b) $W(\tau)$ against exact path sampling',fontsize=8)
    plt.tight_layout(); plt.savefig(O+'prl_bench.pdf'); print('bench ok')
if 'land' in which:
    D=pickle.load(open(P+'atlasA.pkl','rb')); AL=D['AL']; TT=D['TT']; d=D['d']
    M=np.array([[d[(a,T)]['mu'] for T in TT] for a in AL]); CF=np.array([[d[(a,T)]['coh']/d[(a,T)]['mu'] for T in TT] for a in AL])
    fig,ax=plt.subplots(1,2,figsize=(7.0,2.6)); X,Y=np.meshgrid(TT,AL)
    pc=ax[0].pcolormesh(X,Y,np.log10(M),shading='gouraud',cmap='viridis'); plt.colorbar(pc,ax=ax[0],label=r'$\log_{10}\mu$ ($ea^2/\hbar$)')
    ax[0].contour(X,Y,np.log10(M),levels=np.arange(-3,6,1),colors='w',linewidths=0.5,alpha=0.8)
    ax[0].contour(X,Y,CF,levels=[0.5],colors='#ff6b6b',linewidths=1.4)
    sel=[0,8,15,21,29]
    for j,i in enumerate(sel): ax[1].loglog(TT,M[i],'-',lw=1.4,color=plt.cm.plasma(0.85*j/(len(sel)-1)),label=rf'$\alpha_H={AL[i]:.2g}$')
    ax[1].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[1].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[1].legend(fontsize=6.2,loc='upper right',ncol=1)
    ax[1].set_title(r'(b) $\mu(T)$ at fixed coupling',fontsize=8)
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel(r'$k_BT/\hbar\omega_0$'); ax[0].set_ylabel(r'$\alpha_H$')
    ax[0].set_title('(a) mobility map (900 points)',fontsize=8)
    ax[0].text(0.13,0.09,'band',color='k',fontsize=8,weight='bold'); ax[0].text(2.0,1.6,'hopping',color='w',fontsize=8,weight='bold')
    plt.tight_layout(); plt.savefig(O+'prl_landscape.pdf'); print('land ok')
if 'rub' in which:
    R=pickle.load(open(P+'dense_R.pkl','rb')); TK=R['TK']; r=R['d']; dd=pickle.load(open(P+'design.pkl','rb'))
    fig,ax=plt.subplots(1,2,figsize=(7.0,2.6))
    for a,c,l in [(0,C[0],r'$\mu_b$'),(1,C[1],r'$\mu_c$'),(2,C[2],r'$\mu_a$ (interlayer)')]:
        ax[0].loglog(TK,[r[('3D',T)][a] for T in TK],'-',lw=1.6,color=c,label=l)
    ax[0].set_xlabel('$T$ (K)'); ax[0].set_ylabel(r'$\mu$ (cm$^2$/Vs)'); ax[0].legend(fontsize=6.5)
    ax[0].set_xticks([100,200,300,400]); ax[0].set_xticklabels(['100','200','300','400']); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_title('(a) rubrene hole mobility, 3D crystal',fontsize=8)
    SW=[0.5,0.7,1.0,1.4,2.0,2.8]; SE=[0.25,0.5,0.75,1.0,1.5,2.0]; wP0=14.6; EP0=21.9
    Mm=np.array([[dd[('map',e,w)][0] for w in SW] for e in SE]); X,Y=np.meshgrid(np.array(SW)*wP0,np.array(SE)*EP0)
    ax[1].contourf(X,Y,Mm,levels=np.geomspace(Mm.min(),Mm.max(),14),cmap='viridis',norm=matplotlib.colors.LogNorm())
    cs=ax[1].contour(X,Y,Mm,levels=[25,50,100,200],colors='w',linewidths=0.7); ax[1].clabel(cs,fmt='%d',fontsize=6)
    wp=np.geomspace(wP0/np.sqrt(2),2*wP0,30); ax[1].plot(wp,EP0*(wp/wP0)**-2,'w--',lw=1.2);
    ax[1].plot([wP0],[EP0],'r*',ms=9); ax[1].set_xscale('log')
    ax[1].set_xticks([7,10,15,20,30,40]); ax[1].set_xticklabels(['7','10','15','20','30','40']); ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel(r'intermolecular mode $\hbar\omega_P$ (meV)'); ax[1].set_ylabel(r'$E_P$ (meV)'); ax[1].set_title(r'(b) $\mu_b$ at 300 K (cm$^2$/Vs)',fontsize=8)
    plt.tight_layout(); plt.savefig(O+'prl_rubrene.pdf'); print('rub ok')
if 'rub3' in which:
    from scipy.ndimage import uniform_filter1d
    R=pickle.load(open(P+'dense_R.pkl','rb')); TK=R['TK']; r=R['d']; dd=pickle.load(open(P+'design.pkl','rb')); rq=pickle.load(open(P+'rubqp.pkl','rb')); wH=149.9
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.45),gridspec_kw=dict(width_ratios=[1,1,1.12]))
    for a,c,l3,l2 in [(0,C[0],r'$\mu_b$',r'$\mu_b$ 2D'),(1,C[1],r'$\mu_c$',r'$\mu_c$ 2D'),(2,C[2],r'$\mu_a$',None)]:
        ax[0].loglog(TK,[r[('3D',T)][a] for T in TK],'-',lw=1.5,color=c,label=l3)
        if l2: ax[0].loglog(TK,[r[('2D',T)][a] for T in TK],'--',lw=0.9,color=c)
    ax[0].set_xlabel('$T$ (K)'); ax[0].set_ylabel(r'$\mu$ (cm$^2$/Vs)'); ax[0].legend(fontsize=6.5)
    ax[0].set_xticks([100,200,300,400]); ax[0].set_xticklabels(['100','200','300','400']); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_title('(a) hole mobility tensor',fontsize=8)
    scale={0:1.0,1:(14.43/7.19)**2}
    for a,c in [(0,C[0]),(1,C[1])]:
        for T,ls in [(300,'-'),(150,'--')]:
            Om,sc,si=rq[('3D',T)][a]['spec']; s=(sc+si)*scale[a]; dw=Om[1]-Om[0]; s=uniform_filter1d(s,max(1,int(0.02/dw)))
            E=Om*wH; m=E<400; ax[1].semilogy(E[m],s[m],ls,color=c,lw=1.1,label=f'$\\sigma_{{{"bc"[a]}{"bc"[a]}}}$ {T} K')
    ax[1].axvline(wH,color='gray',lw=0.6,ls=':'); ax[1].set_ylim(3e-3,None)
    ax[1].set_xlabel(r'$\hbar\Omega$ (meV)'); ax[1].set_ylabel(r'Re$\,\sigma/n$ ($e^2b^2/\hbar$)'); ax[1].legend(fontsize=5.8)
    ax[1].set_title('(b) optical conductivity',fontsize=8)
    SW=[0.5,0.7,1.0,1.4,2.0,2.8]; SE=[0.25,0.5,0.75,1.0,1.5,2.0]; wP0=14.6; EP0=21.9
    Mm=np.array([[dd[('map',e,w)][0] for w in SW] for e in SE]); X,Y=np.meshgrid(np.array(SW)*wP0,np.array(SE)*EP0)
    ax[2].contourf(X,Y,Mm,levels=np.geomspace(Mm.min(),Mm.max(),14),cmap='viridis',norm=matplotlib.colors.LogNorm())
    cs=ax[2].contour(X,Y,Mm,levels=[25,50,100,200],colors='w',linewidths=0.7); ax[2].clabel(cs,fmt='%d',fontsize=6)
    wp=np.geomspace(wP0/np.sqrt(2),2*wP0,30); ax[2].plot(wp,EP0*(wp/wP0)**-2,'w--',lw=1.2)
    ax[2].plot([wP0],[EP0],'r*',ms=9); ax[2].set_xscale('log')
    ax[2].set_xticks([7,10,15,20,30,40]); ax[2].set_xticklabels(['7','10','15','20','30','40']); ax[2].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[2].set_xlabel(r'$\hbar\omega_P$ (meV)'); ax[2].set_ylabel(r'$E_P$ (meV)'); ax[2].set_title(r'(c) $\mu_b$ at 300 K (cm$^2$/Vs)',fontsize=8)
    plt.tight_layout(); plt.savefig(O+'prl_rubrene3.pdf'); print('rub3 ok')
