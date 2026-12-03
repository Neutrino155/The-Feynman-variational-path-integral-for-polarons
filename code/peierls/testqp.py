import numpy as np
import rub3d as M
from lat3d import Lattice, solve_qp
from gr2d import L, kT
from rub import J,EH,wP,gP
# 1D check (Peierls only, rubrene 1D parameters): golden rule 6.316, old closure 6.405
L1=Lattice([[1,0,0]],[('b',[1],J,gP,'b')])
r=solve_qp(L1,1e-12,kT,wP,Nk=600,dirs=(0,)); print('1D qp closure Peierls only',round(r['dirs'][0]['mu'],3),'(golden 6.316)  gam',round(r['gam'],4),flush=True)
r=solve_qp(L,1e-12,kT,M.wP,Nk=64,dirs=(0,1)); print('2D qp closure Peierls only: mu_b',round(r['dirs'][0]['mu']*M.units[0],2),'mu_c',round(r['dirs'][1]['mu']*M.units[1],2),'(golden 114.3 / 58.1)  gam',round(r['gam'],4),flush=True)
