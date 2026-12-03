import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, sys, matplotlib
sys.path.insert(0,ROOT+'/continuum_and_lattice')
from style import *
mb=pickle.load(open('mb.pkl','rb')); m3=pickle.load(open('mb3.pkl','rb'))
try: m4=pickle.load(open('mb4.pkl','rb'))
except: m4={}
pts=[(0.0,0.4,1.0),(0.0,0.8,1.0),(0.5,0.4,0.5),(0.5,0.8,0.5),(0.5,0.8,1.0),(0.5,0.4,2.0),(0.5,0.8,2.0),(1.5,0.8,1.0)]
lab=[rf'$\alpha_H={a:g}$'+'\n'+rf'$g_P={g:g}$'+'\n'+rf'$\omega_P={w:g}$' for a,g,w in pts]
one=[mb[p]['one']-mb[p]['ED'] for p in pts]; two=[mb[p]['two']-mb[p]['ED'] for p in pts]
full=[min([m3[p]['best']]+([m4[p]['ladder']] if p in m4 else []))-mb[p]['ED'] for p in pts]
x=np.arange(len(pts)); w=0.26
fig,ax=plt.subplots(figsize=(7.0,2.4))
ax.bar(x-w,one,w,color=C[0],label='one bond'); ax.bar(x,two,w,color=C[1],label='two different bonds')
ax.bar(x+w,full,w,color=C[2],label='+ same-bond multiphonon')
ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=6); ax.set_ylabel(r'$E_{\rm bound}-E_{\rm ED}$ ($\hbar\omega_H$)')
ax.legend(fontsize=7); plt.tight_layout(); plt.savefig('figs_mb.pdf')
for p,a,b,c in zip(pts,one,two,full): print(p,round(a,3),round(b,3),round(c,3))
