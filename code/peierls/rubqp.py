import numpy as np, pickle, sys, time
import rub3d as M
from lat3d import solve_qp
out={}
TK=[300,100,150,200,250,350,400] if len(sys.argv)<2 else [int(x) for x in sys.argv[1:]]
for T in TK:
    for name,L,kw in [('2D',M.lat2d(),dict(Nk=64,dirs=(0,1))),('3D',M.lat3d_(),dict(Nk=16,dirs=(0,1,2)))]:
        t0=time.time(); r=solve_qp(L,M.EH,T*M.kB,M.wP,**kw)
        out[(name,T)]={a:dict(mu=r['dirs'][a]['mu']*M.units[a],coh=r['dirs'][a]['mu_coh']*M.units[a],inc=r['dirs'][a]['mu_inc']*M.units[a],P=r['dirs'][a]['mu_P']*M.units[a],
                       spec=(r['Om'],r['dirs'][a]['sc'],r['dirs'][a]['si']) if T in (150,300) else None) for a in r['dirs']}
        out[(name,T,'gam')]=r['gam']
        print(name,T,{a:round(v['mu'],2) for a,v in out[(name,T)].items()},'width(meV)',round(r['gam']*M.wH,1),round(time.time()-t0),'s',flush=True)
        pickle.dump(out,open('rubqp.pkl','wb'))
