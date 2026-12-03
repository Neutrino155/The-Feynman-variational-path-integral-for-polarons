import json,re,glob,numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from ed import exact_grand
plt.rcParams.update({'font.size':9})
# ---- fig 1: many-polaron bound
def parse(f):
    s=open(f).read(); d={}
    for k in ['g','exact','bound','gap']:
        m=re.search(k+r'=([-\d.]+)',s); d[k]=float(m.group(1))
    d['err']=float(re.search(r'\+-([\d.]+)',s).group(1)); return d
G=[parse(f) for f in sorted(glob.glob('out_b4_*.txt'))]
S=[parse(f) for f in sorted(glob.glob('sym_b4_*.txt'))]
G=sorted(G,key=lambda d:d['g']); S=sorted(S,key=lambda d:d['g'])
gg=np.linspace(0,1.6,33); ex=[exact_grand(4,1,1,g,-2*g*g)[0] for g in gg]
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
ax[0].plot(gg,ex,'k-',label='exact (ED)')
ax[0].errorbar([d['g'] for d in G],[d['bound'] for d in G],[d['err'] for d in G],fmt='o',mfc='none',color='C0',label='Gaussian phonon trial')
ax[0].errorbar([d['g'] for d in S],[d['bound'] for d in S],[d['err'] for d in S],fmt='s',ms=3.5,color='C3',label='symmetry-restored')
ax[0].set_xlabel(r'$g/\omega_0$'); ax[0].set_ylabel(r'$\Omega/\hbar\omega_0$'); ax[0].legend(frameon=False,fontsize=7.5); ax[0].set_title('(a) grand potential, $\\beta\\omega_0=4$',fontsize=9)
ax[1].errorbar([d['g'] for d in G],[d['gap'] for d in G],[d['err'] for d in G],fmt='o',mfc='none',color='C0')
ax[1].errorbar([d['g'] for d in S],[d['gap'] for d in S],[d['err'] for d in S],fmt='s',ms=3.5,color='C3')
ax[1].axhline(np.log(2)/4,ls=':',color='gray'); ax[1].text(0.05,np.log(2)/4+0.006,r'$\ln 2/\beta$',color='gray',fontsize=8)
ax[1].set_yscale('log'); ax[1].set_ylim(1e-4,0.6); ax[1].set_xlabel(r'$g/\omega_0$'); ax[1].set_ylabel(r'$\Omega_{\rm bound}-\Omega_{\rm exact}$'); ax[1].set_title('(b) gap of the bound',fontsize=9)
fig.tight_layout(); fig.savefig('fig_manypolaron_bound.pdf'); fig.savefig('fig_manypolaron_bound.png',dpi=160)
# ---- fig 2: energy balance
eb=json.load(open('eb.json'))
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
summary=[]
for k,c in zip(['1_1.0','1_3.0','3_1.0','3_3.0'],['C0','C1','C2','C3']):
    a,b=k.split('_'); R=np.array(eb[k]['rows'],dtype=float)
    lab=fr'$\alpha={a}$, $k_BT={1/float(b):.2g}\hbar\omega_0$'
    ax[0].plot(R[:,0],R[:,1],'--',color=c,lw=1); ax[0].plot(R[:,0],R[:,4],'-',color=c,lw=1.4,label=lab)
    ax[1].semilogy(R[:,0],R[:,3]*float(b),'-',color=c,label=lab)
    ok=np.isfinite(R[:,4]); i=np.nanargmax(R[:,4]); j=np.argmax(R[:,1])
    vmax=R[ok,0].max()
    summary.append((a,b,R[i,0],R[i,4],R[j,0],R[j,1],R[i,3]*float(b),vmax))
ax[0].set_xlabel(r'drift velocity $V/(r_0\omega_0)$'); ax[0].set_ylabel(r'friction $eE$ (polaron units)'); ax[0].set_xlim(0,8)
ax[0].set_title('(a) dashed: Thornber–Feynman; solid: + energy balance',fontsize=8.5); ax[0].legend(frameon=False,fontsize=7)
ax[1].set_xlabel(r'$V/(r_0\omega_0)$'); ax[1].set_ylabel(r'$T_e/T$'); ax[1].set_xlim(0,3.2); ax[1].set_title('(b) electron temperature',fontsize=9)
fig.tight_layout(); fig.savefig('fig_energy_balance.pdf'); fig.savefig('fig_energy_balance.png',dpi=160)
for s in summary: print("alpha=%s beta=%s  EB: Vmax=%.2f Fmax=%.3f | TF: V=%.2f F=%.3f (max on grid) | Te/T at EB max=%.2f | last V with steady state=%.2f"%s)
print([(d['g'],d['exact'],d['bound'],d['err']) for d in G]); print([(d['g'],d['exact'],d['bound'],d['err']) for d in S])
