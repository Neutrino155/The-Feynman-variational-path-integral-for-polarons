import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, re
from style import *
OUT=ROOT+'/../figs/'
def parse(files):
    rows=[]
    for f in files:
        for line in open(f):
            m=re.match(r'\[\s*([^\]]+)\]\s*\[',line)
            if m: rows.append([float(x) for x in m.group(1).split()])
    return np.array(sorted(rows))
L1=np.load('lat_n1.npy'); L3=parse(['/tmp/lat3.log','/tmp/lat3b.log','/tmp/lat3c.log'])
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
for a_,L,n in [(ax[0],L1,1),(ax[1],L3,3)]:
    a,E1,E2,pt,sc,Jp=L.T
    from scipy.special import expi
    J=1.0; g2=2*n*a/1.0
    sc=-g2-2*n*J*np.exp(-g2)-2*n*J**2*np.exp(-2*g2)*(expi(2*g2)-np.euler_gamma-np.log(2*g2))+2*n*J
    a_.plot(a,E1/a,'o-',ms=3.5,color=C[0],label='renormalised walk')
    a_.plot(a,E2/a,'s-',ms=3.5,color=C[1],label='memory walk')
    a_.plot(a,pt/a,'--',color=C[2],label='2nd-order perturbation')
    m=sc<pt; a_.plot(a[m],sc[m]/a[m],':',lw=1.8,color=C[3],label='strong-coupling PT (Lang–Firsov + $J^2$)')
    a_.set_xlabel(r'$\alpha_H$'); a_.set_ylabel(r'$(E+2nJ)/\alpha_H$  ($\hbar\omega_0$)')
    a_.set_title(f'({"ab"[n//3]}) {n}D, $\\gamma=1$',fontsize=9)
ax[0].legend(); plt.tight_layout(); plt.savefig(OUT+'lat_energy.pdf'); print('ok')
