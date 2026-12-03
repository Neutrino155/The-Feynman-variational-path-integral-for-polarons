import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
which=sys.argv[1:]
def xt(ax,ticks):
    ax.set_xscale('log'); ax.set_xticks(ticks); ax.set_xticklabels([f'{t:g}' for t in ticks]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
if 'ret' in which:
    D=pickle.load(open('dense_ret.pkl','rb')); TT=D['TT']; r=D['d']
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.6))
    for j,a in enumerate([0.25,0.5,0.75,1.0,1.5]):
        if (a,TT[0]) not in r: continue
        ax[0].loglog(TT,[r[(a,T)]['mu_gb'] for T in TT],'--',color=C[j],lw=0.9)
        ax[0].loglog(TT,[r[(a,T)]['mu_ret'] for T in TT],'-',color=C[j],lw=1.4,label=rf'$\alpha_H={a:g}$')
        ax[1].plot(TT,[r[(a,T)]['f_gb']/r[(a,T)]['g'] for T in TT],'--',color=C[j],lw=0.9)
        ax[1].plot(TT,[r[(a,T)]['f_ret']/r[(a,T)]['g'] for T in TT],'-',color=C[j],lw=1.4,label=rf'$\alpha_H={a:g}$')
    for k in (0,1): ax[k].set_xlabel(r'$k_BT/\hbar\omega_0$'); xt(ax[k],[0.25,0.5,1,2,3])
    ax[0].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[0].legend(fontsize=6); ax[0].set_title('(a) mobility: retarded (solid), static (dashed)',fontsize=8)
    ax[1].set_ylabel(r'$f/g$'); ax[1].set_ylim(0,1.05); ax[1].set_title('(b) dressing fraction',fontsize=8)
    plt.tight_layout(); plt.savefig('figs_ret.pdf'); print('ret ok')
if 'P' in which:
    D=pickle.load(open('dense_P.pkl','rb')); TT=D['TT']; r=D['d']; cols={0.0:'k',0.2:C[0],0.4:C[1],0.8:C[2]}
    fig,ax=plt.subplots(1,4,figsize=(7.4,2.3))
    for k,a in enumerate([0.0,0.25,1.0,2.0]):
        for g in [0.0,0.2,0.4,0.8]:
            if (a,g,TT[0]) not in r: continue
            ax[k].loglog(TT,[r[(a,g,T)]['mu'] for T in TT],'-',lw=1.3,color=cols[g],label=rf'$g_P={g:g}$')
        ax[k].set_title(rf'({"abcd"[k]}) $\alpha_H={a:g}$',fontsize=8); ax[k].set_xlabel(r'$k_BT/\hbar\omega_0$'); xt(ax[k],[0.35,0.5,1,2])
        ax[k].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for k,t in [(2,[0.2,0.5,1,2]),(3,[0.1,0.2,0.3])]:
        ax[k].set_yticks(t); ax[k].set_yticklabels([f'{x:g}' for x in t])
    ax[0].set_ylabel(r'$\mu$ ($ea^2/\hbar$)'); ax[1].legend(fontsize=6,loc='lower left')
    plt.tight_layout(); plt.savefig('figs_mobP.pdf'); print('P ok')
if 'rub' in which:
    from scipy.ndimage import uniform_filter1d
    D=pickle.load(open('dense_R.pkl','rb')); TK=D['TK']; r=D['d']; rq=pickle.load(open('rubqp.pkl','rb')); rw=pickle.load(open('rub3d.pkl','rb')); wH=149.9
    fig,ax=plt.subplots(1,3,figsize=(7.4,2.5),gridspec_kw=dict(width_ratios=[1.15,0.8,1.15]))
    for a,c,l3,l2 in [(0,C[0],r'$\mu_b$ 3D',r'$\mu_b$ 2D'),(1,C[1],r'$\mu_c$ 3D',r'$\mu_c$ 2D'),(2,C[2],r'$\mu_a$ 3D',None)]:
        ax[0].loglog(TK,[r[('3D',T)][a] for T in TK],'-',lw=1.4,color=c,label=l3)
        if l2: ax[0].loglog(TK,[r[('2D',T)][a] for T in TK],'--',color=c,lw=1,label=l2)
    ax[0].set_xlabel('$T$ (K)'); ax[0].set_ylabel(r'$\mu$ (cm$^2$/Vs)'); ax[0].legend(fontsize=6,ncol=2)
    ax[0].set_xticks([100,200,300,400]); ax[0].set_xticklabels(['100','200','300','400']); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_title('(a) hole mobility tensor',fontsize=8)
    labs=['GR$^*$','W$^*$','QP$^*$','W','QP']
    mb=[114.3,47.6,78.5,rw[('2D','A',300)][0]['mu'],rq[('2D',300)][0]['mu']]; mc=[58.1,41.3,40.9,rw[('2D','A',300)][1]['mu'],rq[('2D',300)][1]['mu']]
    x=np.arange(5); ax[1].bar(x-0.18,mb,0.36,color=C[0],label=r'$\mu_b$'); ax[1].bar(x+0.18,mc,0.36,color=C[1],label=r'$\mu_c$')
    ax[1].set_xticks(x); ax[1].set_xticklabels(labs,fontsize=7); ax[1].set_ylabel(r'$\mu$ at 300 K (cm$^2$/Vs)'); ax[1].legend(fontsize=6)
    ax[1].set_title('(b) 2D closures ($^*$Peierls only)',fontsize=8)
    scale={0:1.0,1:(14.43/7.19)**2}
    for a,c in [(0,C[0]),(1,C[1])]:
        for T,ls in [(300,'-'),(150,'--')]:
            Om,sc,si=rq[('3D',T)][a]['spec']; s=(sc+si)*scale[a]; dw=Om[1]-Om[0]; s=uniform_filter1d(s,max(1,int(0.02/dw)))
            E=Om*wH; m=E<400; ax[2].semilogy(E[m],s[m],ls,color=c,lw=1.1,label=f'$\\sigma_{{{"bc"[a]}{"bc"[a]}}}$, {T} K')
    ax[2].axvline(wH,color='gray',lw=0.6,ls=':'); ax[2].set_ylim(3e-3,None)
    ax[2].set_xlabel(r'$\hbar\Omega$ (meV)'); ax[2].set_ylabel(r'Re$\,\sigma(\Omega)/n$ ($e^2b^2/\hbar$)'); ax[2].legend(fontsize=6)
    ax[2].set_title('(c) optical conductivity (3D)',fontsize=8)
    plt.tight_layout(); plt.savefig('figs_rubqp.pdf'); print('rub ok')
if 'dmft' in which:
    D=pickle.load(open('dense_dmft.pkl','rb')); TT=D['TT']; r=D['d']
    dd=np.load(ROOT+'/dmft_comparison/mu_scan.npy',allow_pickle=True).item(); al=list(dd['al']); Ts=dd['Ts']; mu=dd['mu']; mu2=dd['mu2']
    fig,ax=plt.subplots(2,3,figsize=(7.2,4.4))
    for k,a in enumerate([0.2,0.5,1.0,1.5,2.0,3.0]):
        A=ax.flat[k]; y=np.array([r.get((a,T),np.nan) for T in TT]); ok=np.isfinite(y)&(y>0)&(TT>=0.45)
        A.loglog(TT[ok],y[ok],'-',color=C[0],lw=1.4,label='variational')
        i=al.index(a); dm=[]
        for j,T in enumerate(Ts):
            md=mu2[i,j] if np.isfinite(mu2[i,j]) else mu[i,j]; ok_=not (np.isfinite(mu2[i,j]) and abs(mu2[i,j]/mu[i,j]-1)>0.2)
            if np.isfinite(md) and md>0: dm.append((T,md,ok_))
        A.loglog([t for t,m,o in dm if o],[m for t,m,o in dm if o],'s',color=C[1],ms=4,label='DMFT')
        A.loglog([t for t,m,o in dm if not o],[m for t,m,o in dm if not o],'s',mfc='none',color=C[1],ms=4,label='DMFT (not converged)')
        A.set_title(rf'$\alpha_H={a:g}$',fontsize=8); xt(A,[0.3,0.5,1,2,4])
        A.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if k>=3: A.set_xlabel(r'$k_BT/\hbar\omega_0$')
        if k%3==0: A.set_ylabel(r'$\mu_{\rm DC}$ ($ea^2/\hbar$)')
    ax.flat[0].legend(fontsize=6)
    plt.tight_layout(); plt.savefig('coplot_dmft_mu.pdf'); print('dmft ok')
