import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from scipy.ndimage import uniform_filter1d
which=sys.argv[1:]
if 'rub' in which:
    D=pickle.load(open('dense_R.pkl','rb')); TK=D['TK']; r=D['d']; rq=pickle.load(open('rubqp.pkl','rb')); wH=149.9
    fig,ax=plt.subplots(1,2,figsize=(7.0,2.6))
    for a,c,l3,l2 in [(0,C[0],r'$\mu_b$ 3D',r'$\mu_b$ 2D'),(1,C[1],r'$\mu_c$ 3D',r'$\mu_c$ 2D'),(2,C[2],r'$\mu_a$ 3D',None)]:
        ax[0].loglog(TK,[r[('3D',T)][a] for T in TK],'-',lw=1.5,color=c,label=l3)
        if l2: ax[0].loglog(TK,[r[('2D',T)][a] for T in TK],'--',color=c,lw=1,label=l2)
    ax[0].set_xlabel('$T$ (K)'); ax[0].set_ylabel(r'$\mu$ (cm$^2$/Vs)'); ax[0].legend(fontsize=6.5,ncol=2)
    ax[0].set_xticks([100,200,300,400]); ax[0].set_xticklabels(['100','200','300','400']); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_title('(a) hole mobility tensor',fontsize=8)
    scale={0:1.0,1:(14.43/7.19)**2}
    for a,c in [(0,C[0]),(1,C[1])]:
        for T,ls in [(300,'-'),(150,'--')]:
            Om,sc,si=rq[('3D',T)][a]['spec']; s=(sc+si)*scale[a]; dw=Om[1]-Om[0]; s=uniform_filter1d(s,max(1,int(0.02/dw)))
            E=Om*wH; m=E<400; ax[1].semilogy(E[m],s[m],ls,color=c,lw=1.1,label=f'$\\sigma_{{{"bc"[a]}{"bc"[a]}}}$, {T} K')
    ax[1].axvline(wH,color='gray',lw=0.6,ls=':'); ax[1].text(wH*1.03,0.25,r'$\hbar\omega_H$',fontsize=7,color='gray')
    ax[1].set_ylim(3e-3,None); ax[1].set_xlabel(r'$\hbar\Omega$ (meV)'); ax[1].set_ylabel(r'Re$\,\sigma(\Omega)/n$ ($e^2b^2/\hbar$)'); ax[1].legend(fontsize=6.5)
    ax[1].set_title('(b) optical conductivity',fontsize=8)
    plt.tight_layout(); plt.savefig(ROOT+'/../figs/rubrene_mu.pdf'); print('rub ok')
if 'design' in which:
    d=pickle.load(open('design.pkl','rb'))
    SW=[0.5,0.7,1.0,1.4,2.0,2.8]; SE=[0.25,0.5,0.75,1.0,1.5,2.0]
    SE=[e for e in SE if all(('map',e,w) in d for w in SW)]
    M=np.array([[d[('map',e,w)][0] for w in SW] for e in SE])
    fig,ax=plt.subplots(1,3,figsize=(7.4,2.6))
    wP0=14.6; EP0=21.9
    X,Y=np.meshgrid(np.array(SW)*wP0,np.array(SE)*EP0)
    pc=ax[0].contourf(X,Y,M,levels=np.geomspace(M.min(),M.max(),14),cmap='viridis',norm=matplotlib.colors.LogNorm())
    cs=ax[0].contour(X,Y,M,levels=[25,50,100,200],colors='w',linewidths=0.7); ax[0].clabel(cs,fmt='%d',fontsize=6)
    wpath=np.geomspace(wP0/np.sqrt(2),2*wP0,30); Epath=EP0*(wpath/wP0)**-2
    ax[0].plot(wpath,Epath,'w--',lw=1.2); ax[0].text(22,9.5,r'fixed $\partial J/\partial Q$',color='w',fontsize=6.5)
    ax[0].plot([wP0],[EP0],'r*',ms=9); ax[0].set_xscale('log')
    from scipy.interpolate import RegularGridInterpolator
    Ig=RegularGridInterpolator((np.log(np.array(SE)*EP0),np.log(np.array(SW)*wP0)),np.log(M))
    mpath=np.exp(Ig(np.c_[np.log(Epath),np.log(wpath)]))
    ax[0].set_xlabel(r'$\hbar\omega_P$ (meV)'); ax[0].set_ylabel(r'$E_P$ (meV)'); ax[0].set_title(r'(a) $\mu_b$ at 300 K (cm$^2$/Vs)',fontsize=8)
    ax[0].set_xticks([7,10,15,20,30,40]); ax[0].set_xticklabels(['7','10','15','20','30','40']); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for j,e in enumerate(SE):
        ax[1].semilogy(np.array(SW)*wP0,[d[('map',e,w)][0] for w in SW],'o-',ms=3,color=plt.cm.viridis(j/len(SE)),label=rf'$E_P={e*EP0:.0f}$ meV')
    ax[1].semilogy(wpath,mpath,'k-',lw=2,label=r'fixed $\partial J/\partial Q$')
    ax[1].set_xscale('log'); ax[1].set_xticks([7,10,15,20,30,40]); ax[1].set_xticklabels(['7','10','15','20','30','40']); ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_yticks([30,50,100,200,300]); ax[1].set_yticklabels(['30','50','100','200','300']); ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel(r'$\hbar\omega_P$ (meV)'); ax[1].set_ylabel(r'$\mu_b$ (cm$^2$/Vs)'); ax[1].legend(fontsize=5.5); ax[1].set_title('(b) stiffening the bond modes',fontsize=8)
    sb=[x for x in [0.3,0.5,0.7,0.82,0.9,1.0] if ('share',x) in d]
    if sb:
        ax[2].plot(sb,[d[('share',x)][0] for x in sb],'o-',ms=3,color=C[0],label=r'$\mu_b$'); ax[2].plot(sb,[d[('share',x)][1] for x in sb],'s-',ms=3,color=C[1],label=r'$\mu_c$')
        t=ax[2].twinx(); t.plot(sb,[d[('share',x)][0]/d[('share',x)][1] for x in sb],'k--',lw=1); t.set_ylabel(r'$\mu_b/\mu_c$ (dashed)',fontsize=7); t.set_ylim(1.5,2.0)
        ax[2].axvline(0.915,color='gray',lw=0.6,ls=':')
    ax[2].set_xlabel(r'share of $E_P$ on $b$ bonds'); ax[2].set_ylabel(r'$\mu$ (cm$^2$/Vs)'); ax[2].legend(fontsize=6,loc='upper left'); ax[2].set_title('(c) direction of the Peierls coupling',fontsize=8)
    plt.tight_layout(); plt.savefig(ROOT+'/../figs/rubrene_design.pdf'); print('design ok')
