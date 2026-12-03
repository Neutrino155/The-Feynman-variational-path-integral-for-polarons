import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, pickle, warnings, time; warnings.filterwarnings('ignore')
import memB, dressed
from dressedP import solve as solveP
from bench4 import W_tau, CHI
log=lambda *a: print(time.strftime('%H:%M'),*a,flush=True)
TR=list(np.geomspace(0.25,3,16)); TP=list(np.geomspace(0.35,2.0,16)); TB=[0.5,1.0,2.0]
need={0.25:TR+TP+TB,0.5:TR,0.75:TR,1.0:TR+TP+TB,1.5:TR,2.0:TP+TB}
best={}
for a,Ts in need.items():
    Ts=sorted(set(round(t,6) for t in Ts)); up={};dn={}
    w=None
    for T in Ts: m=memB.solve(a,1/T,warm=w,quick=w is not None); w=m['rates']; up[T]=m
    w=None
    for T in Ts[::-1]: m=memB.solve(a,1/T,warm=w,quick=w is not None); w=m['rates']; dn[T]=m
    for T in Ts: best[(a,T)]=up[T] if up[T]['F']<=dn[T]['F'] else dn[T]
    log('memB',a,'done'); pickle.dump(best,open('memB_best.pkl','wb'))
def mb(a,T): return best[(a,round(T,6))]
# retarded vs static, dense
out={}
for a in [0.25,0.5,0.75,1.0,1.5]:
    for T in TR:
        m=mb(a,T); rs=dressed.solve(a,T,chi_target=m['chi0']); rr=dressed.solve(a,T,chi_target=m['chi0'],f_fixed=m['f_ret'])
        out[(a,T)]=dict(f_ret=m['f_ret'],f_gb=rs['f'],g=rs['g'],mu_gb=rs['mu'],mu_ret=rr['mu'],F=m['F'])
pickle.dump(dict(TT=np.array(TR),d=out),open('dense_ret.pkl','wb')); log('dense_ret done')
# benchmark
bo={}
for (a,T),c in CHI.items():
    d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); Wd=d['W'].mean(0); tau=d['tau']; beta=d['beta']
    m=mb(a,T); rs=dressed.solve(a,T,chi_target=c); rr=dressed.solve(a,T,chi_target=c,f_fixed=m['f_ret'])
    bo[(a,T)]=dict(gb=np.max(np.abs(W_tau(rs['resig'],tau,beta)/Wd-1)),ret=np.max(np.abs(W_tau(rr['resig'],tau,beta)/Wd-1)),f=m['f_ret']/rs['g'])
    log('bench',a,T,round(bo[(a,T)]['gb'],3),round(bo[(a,T)]['ret'],3))
pickle.dump(bo,open('benchRet2.pkl','wb'))
# Peierls with retarded dressing
D=pickle.load(open('dense_P.pkl','rb')); outP=dict(D['d'])
for a in [0.25,1.0,2.0]:
    for T in TP:
        m=mb(a,T)
        for g in [0.0,0.2,0.4,0.8]:
            r=solveP(a,T,gP=g,f_fixed=m['f_ret']); outP[(a,g,T)]=dict(mu=r['mu'],mu_coh=r['mu_coh'],mu_inc=r['mu_inc'],mu_P=r['mu_P'],f=m['f_ret'])
    log('peierls ret',a)
pickle.dump(dict(TT=np.array(TP),d=outP),open('dense_P.pkl','wb'))
# rubrene remaining
import rub3d as M
from lat3d import solve_qp
try: R=pickle.load(open('dense_R.pkl','rb'))
except: R=dict(TK=np.linspace(100,400,16),d={})
for T in R['TK']:
    if ('3D',T) in R['d'] and ('2D',T) in R['d']: continue
    for name,L,kw in [('3D',M.lat3d_(),dict(Nk=16,dirs=(0,1,2))),('2D',M.lat2d(),dict(Nk=64,dirs=(0,1)))]:
        r=solve_qp(L,M.EH,T*M.kB,M.wP,**kw); R['d'][(name,T)]={a:r['dirs'][a]['mu']*M.units[a] for a in r['dirs']}
    pickle.dump(R,open('dense_R.pkl','wb')); log('rubrene',T)
# DMFT comparison, dense
TT=np.geomspace(0.3,4.5,22); od={}
for a in [0.2,0.5,1.0,1.5,2.0,3.0]:
    for T in TT:
        try: od[(a,T)]=dressed.solve(a,T,dim=3)['mu']
        except Exception: od[(a,T)]=np.nan
    pickle.dump(dict(TT=TT,d=od),open('dense_dmft.pkl','wb')); log('dmft',a)
log('ALL DONE')
