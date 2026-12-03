import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
from scipy.special import iv
from math import comb, factorial
from pimc import run
from tbfit import bridge_tb, fit_tb
OUT=ROOT+'/../figs/'
plt.rcParams.update({'axes.titlesize':9})
# Fig 1 validation
from dbg2 import histG
beta=1.0; h=histG(1.0,beta,200000,9); h/=h.sum()
ex=np.array([(beta**n/factorial(n)*comb(n,n//2) if n%2==0 else 0) for n in range(10)])/iv(0,2*beta)
W,Nk=run(1.0,1e-12,4.0,20000,2000,32,5,52); tau=np.arange(32)*4.0/32; x=np.arange(-60,61)
exW=[np.sum(x**2*iv(x,2*t)*iv(x,2*(4.0-t)))/iv(0,8.0) for t in tau]
fig,ax=plt.subplots(1,2,figsize=(7.4,2.9))
ax[0].bar(np.arange(10)[::2]-0.2,h[:10:2],width=0.4,color=C[0],label='Monte Carlo')
ax[0].bar(np.arange(10)[::2]+0.2,ex[::2],width=0.4,color=C[1],label='exact')
ax[0].set_xlabel('number of jumps $N$'); ax[0].set_ylabel('$P(N)$'); ax[0].set_title(r'(a) free walk bridge, $\beta=1/J$'); ax[0].legend(fontsize=7)
ax[1].errorbar(tau,W.mean(0),yerr=W.std(0)/np.sqrt(len(W)),fmt='o',ms=3,color=C[0],label='Monte Carlo')
ax[1].plot(tau,exW,'-',color=C[1],label='exact bridge')
ax[1].set_xlabel(r'$J\tau$'); ax[1].set_ylabel(r'$W(\tau)$ (sites$^2$)'); ax[1].set_title(r'(b) displacement, $\beta=4/J$'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT+'pimc_valid.pdf')
# Fig 2 W(tau) interacting
fig,ax=plt.subplots(1,3,figsize=(7.6,2.7))
for k,(a,b,tm) in enumerate([(0.5,30.0,3.0),(1.5,40.0,4.0),(2.5,80.0,6.0)]):
    W=np.load(f'W_{a}_{b}.npy'); G=W.shape[1]; tau=np.arange(G)*b/G
    ax[k].errorbar(tau,W.mean(0),yerr=W.std(0)/np.sqrt(len(W)),fmt='o',ms=2.5,color=C[0],label='PIMC')
    m=(tau>=tm)&(tau<=b-tm)
    from scipy.optimize import least_squares
    w=W.mean(0); r=least_squares(lambda p: p[0]+bridge_tb(tau[m],b,np.exp(p[1]))-w[m],[w[m].min(),np.log(0.1)])
    tt=np.linspace(tm,b-tm,100); ax[k].plot(tt,r.x[0]+bridge_tb(tt,b,np.exp(r.x[1])),'-',color=C[1],label='polaron-band bridge fit')
    ax[k].set_title(rf'$\alpha_H={a:g}$, $\beta={b:g}$'); ax[k].set_xlabel(r'$\omega_0\tau$')
ax[0].set_ylabel(r'$W(\tau)$'); ax[0].legend(fontsize=6.5,loc='lower center')
plt.tight_layout(); plt.savefig(OUT+'pimc_W.pdf')
# Fig 3 masses
al=[0.5,1.5,2.5]; ed=[1.47,4.94,49.2]; pim=[1.37,4.30,63.9]; pime=[0.02,0.09,3.0]
tT1=[1.29,2.49,125.5]; tmem=[1.31,3.40,5.6e4]
import lattice
rw=[1/lattice.solve_T1(a,1.0,1)[0] for a in al]
fig,ax=plt.subplots(1,1,figsize=(5.0,3.2))
ax.semilogy(al,ed,'k*',ms=9,label='exact diagonalisation (lowest $K$)')
ax.errorbar(al,pim,yerr=pime,fmt='o',ms=5,color=C[0],label='jump-process PIMC')
ax.semilogy(al,tT1,'s--',ms=4,color=C[1],label='tilted bound, renormalised walk')
ax.semilogy(al,tmem,'^--',ms=4,color=C[2],label='tilted bound, memory walk')
ax.semilogy(al,rw,'v:',ms=4,color=C[3],label=r"renormalised walk $J/J'$")
ax.set_xlabel(r'$\alpha_H$'); ax.set_ylabel(r'$m^*/m_0$'); ax.set_title(r'1D Holstein polaron mass, $\gamma=1$'); ax.legend(fontsize=6.5,loc='upper left')
plt.tight_layout(); plt.savefig(OUT+'masses.pdf'); print('ok', np.round(rw,2))
