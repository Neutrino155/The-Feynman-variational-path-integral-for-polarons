import numpy as np, pickle, time, warnings; warnings.filterwarnings('ignore')
import rub3d as M, dressed
from lat3d import solve_qp
log=lambda *a: print(time.strftime('%H:%M'),*a,flush=True)
R=pickle.load(open('dense_R.pkl','rb'))
for T in R['TK']:
    if ('3D',T) in R['d'] and ('2D',T) in R['d']: continue
    for name,L,kw in [('3D',M.lat3d_(),dict(Nk=16,dirs=(0,1,2))),('2D',M.lat2d(),dict(Nk=48,dirs=(0,1)))]:
        r=solve_qp(L,M.EH,T*M.kB,M.wP,**kw); R['d'][(name,T)]={a:r['dirs'][a]['mu']*M.units[a] for a in r['dirs']}
    pickle.dump(R,open('dense_R.pkl','wb')); log('rubrene',T,round(R['d'][('3D',T)][0],2))
TT=np.geomspace(0.3,4.5,22); od={}
for a in [0.2,0.5,1.0,1.5,2.0,3.0]:
    for T in TT:
        try: od[(a,T)]=dressed.solve(a,T,dim=3)['mu']
        except Exception: od[(a,T)]=np.nan
    pickle.dump(dict(TT=TT,d=od),open('dense_dmft.pkl','wb')); log('dmft',a)
log('ALL DONE')
