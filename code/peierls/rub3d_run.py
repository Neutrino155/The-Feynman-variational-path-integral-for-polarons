import numpy as np, pickle
import rub3d as M
from lat3d import Lattice, solve
out={}
def latB(dim):   # scenario B: equal Peierls coupling on every coupled bond
    n=2+4+(4 if dim==3 else 0); g=np.sqrt(M.EP*M.wP/n)
    b=[('b',[1,1,0][:dim],M.Jb,g,'b'),('b2',[2,2,0][:dim],M.Jb2,0.0,'b'),('AC1',[1,0,0][:dim],M.Jd,g,'d'),('AC2',[0,1,0][:dim],M.Jd,g,'d')]
    P=[[.5,.5,0],[.5,-.5,0]]
    if dim==3: P=P+[[.5,0,.5]]; b+=[('AB1',[0,0,1],M.Ji,g,'i'),('AB2',[1,1,-1],M.Ji,g,'i')]
    return Lattice(P,b),g
gB,_=None,None
for TK in [300,100,150,200,250,350,400]:
    for name,L,kw in [('2D',M.lat2d(),dict(Nk=48,Nq=32,dirs=(0,1))),('3D',M.lat3d_(),dict(Nk=16,Nq=12,dirs=(0,1,2)))]:
        r=solve(L,M.EH,TK*M.kB,M.wP,**kw)
        out[(name,'A',TK)]={a:dict(mu=r['dirs'][a]['mu']*M.units[a],coh=r['dirs'][a]['mu_coh']*M.units[a],inc=r['dirs'][a]['mu_inc']*M.units[a],P=r['dirs'][a]['mu_P']*M.units[a],
                             spec=(r['Om'],r['dirs'][a]['sc'],r['dirs'][a]['si']) if TK in (150,300) else None) for a in r['dirs']}
        print(name,'A',TK,{a:round(v['mu'],2) for a,v in out[(name,'A',TK)].items()},flush=True)
        pickle.dump(out,open('rub3d.pkl','wb'))
    if TK==300:
        for dim,kw in [(2,dict(Nk=48,Nq=32,dirs=(0,1))),(3,dict(Nk=16,Nq=12,dirs=(0,1,2)))]:
            L,g=latB(dim); r=solve(L,M.EH,TK*M.kB,M.wP,**kw)
            out[(f'{dim}D','B',TK)]={a:dict(mu=r['dirs'][a]['mu']*M.units[a]) for a in r['dirs']}
            print(f'{dim}D','B (equal g=%.2f meV)'%(g*M.wH),TK,{a:round(v['mu'],2) for a,v in out[(f'{dim}D','B',TK)].items()},flush=True)
            pickle.dump(out,open('rub3d.pkl','wb'))
