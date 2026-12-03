import numpy as np
import rub3d as M
from lat3d import Lattice, solve
from gr2d import L, kT
for kw in [dict(no_deph=True),dict(no_assist=True),dict(no_deph=True,no_assist=True)]:
    r=solve(L,1e-12,kT,M.wP,Nk=48,Nq=32,dirs=(0,1),**kw)
    print(kw,'mu_b',round(r['dirs'][0]['mu']*M.units[0],2),'mu_c',round(r['dirs'][1]['mu']*M.units[1],2),'deph',round(r['deph'],5),flush=True)
