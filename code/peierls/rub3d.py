import numpy as np, time, pickle, sys
from lat3d import Lattice, solve
wH=149.9; EH=106.8/wH; wP=117.9*0.12398/wH; kB=8.617e-2/wH; EP=21.9/wH
Jb,Jd,Ji,Jb2=134.0/wH,28.9/wH,4.1/wH,-10.7/wH
kap2=EP*wP/(2*Jb**2+4*Jd**2+4*Ji**2)          # g_tau = kappa * J_tau, E_P = sum_neighbours g^2/w_P
k=np.sqrt(kap2); gb,gd,gi=k*Jb,k*Jd,k*Ji
units={0:1.602e-19/1.0546e-34*(7.19e-10)**2*1e4, 1:1.602e-19/1.0546e-34*(14.43e-10)**2*1e4, 2:1.602e-19/1.0546e-34*(26.86e-10)**2*1e4}
def lat2d():
    return Lattice([[.5,.5,0],[.5,-.5,0]],[('b',[1,1],Jb,gb,'b'),('b2',[2,2],Jb2,0.0,'b'),('AC1',[1,0],Jd,gd,'d'),('AC2',[0,1],Jd,gd,'d')])
def lat3d_():
    return Lattice([[.5,.5,0],[.5,-.5,0],[.5,0,.5]],[('b',[1,1,0],Jb,gb,'b'),('b2',[2,2,0],Jb2,0.0,'b'),('AC1',[1,0,0],Jd,gd,'d'),('AC2',[0,1,0],Jd,gd,'d'),('AB1',[0,0,1],Ji,gi,'i'),('AB2',[1,1,-1],Ji,gi,'i')])
if __name__=='__main__':
    print('couplings (meV): g_b',round(gb*wH,2),'g_AC',round(gd*wH,2),'g_AB',round(gi*wH,2),' units',{a:round(u,2) for a,u in units.items()},flush=True)
    for name,L,kw in [('2D',lat2d(),dict(Nk=48,Nq=32,dirs=(0,1))),('3D',lat3d_(),dict(Nk=16,Nq=12,dirs=(0,1,2)))]:
        t0=time.time(); r=solve(L,EH,300*kB,wP,**kw)
        print(name,'300K', {a:round(r['dirs'][a]['mu']*units[a],2) for a in r['dirs']},'cm2/Vs  f/g',round(r['f']/r['g'],3),'iters',r['iters'],round(time.time()-t0),'s',flush=True)
