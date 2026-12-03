import numpy as np, pickle, time
import rub3d as M
from lat3d import Lattice, solve_qp
T=300*M.kB; out={}
def lat(EPs,wPs,share_b=None):
    wP=M.wP*wPs; EP=M.EP*EPs
    if share_b is None:   # g proportional to J
        k=np.sqrt(EP*wP/(2*M.Jb**2+4*M.Jd**2)); gb,gd=k*M.Jb,k*M.Jd
    else:                 # fraction share_b of E_P on the two b bonds, rest on the four AC bonds
        gb=np.sqrt(share_b*EP*wP/2); gd=np.sqrt((1-share_b)*EP*wP/4)
    L=Lattice([[.5,.5,0],[.5,-.5,0]],[('b',[1,1],M.Jb,gb,'b'),('b2',[2,2],M.Jb2,0.0,'b'),('AC1',[1,0],M.Jd,gd,'d'),('AC2',[0,1],M.Jd,gd,'d')])
    return L,wP
SW=[0.5,0.7,1.0,1.4,2.0,2.8]; SE=[0.25,0.5,0.75,1.0,1.5,2.0]
for se in SE:
    for sw in SW:
        L,wP=lat(se,sw); r=solve_qp(L,M.EH,T,wP,Nk=48,dirs=(0,1))
        out[('map',se,sw)]=(r['dirs'][0]['mu']*M.units[0],r['dirs'][1]['mu']*M.units[1])
    print(time.strftime('%H:%M'),'E_P scale',se,[round(out[('map',se,sw)][0],1) for sw in SW],flush=True)
    pickle.dump(out,open('design.pkl','wb'))
for sb in [0.3,0.5,0.7,0.82,0.9,1.0]:
    L,wP=lat(1.0,1.0,share_b=sb); r=solve_qp(L,M.EH,T,wP,Nk=48,dirs=(0,1))
    out[('share',sb)]=(r['dirs'][0]['mu']*M.units[0],r['dirs'][1]['mu']*M.units[1])
    print(time.strftime('%H:%M'),'share_b',sb,[round(x,1) for x in out[('share',sb)]],flush=True)
    pickle.dump(out,open('design.pkl','wb'))
print('DONE',flush=True)
