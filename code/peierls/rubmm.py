import numpy as np, pickle, time
import rub3d as M
from lat3d import Lattice, solve_qp
cm=0.12398/M.wH
modes=[(57.8,0.85),(59.6,0.83),(89.0,4.8),(107.3,2.8),(139.1,3.7)]          # Ordejon Table IV: omega (cm^-1), |omega g_i| (meV)
w2=np.array([x[1]**2 for x in modes]); lam=w2/w2.sum(); wm=np.array([x[0]*cm for x in modes])
S=np.sum(lam/wm)                                                                # E_P = sum_nb g^2 sum_m lam_m/w_m
k2=M.EP/(S*(2*M.Jb**2+4*M.Jd**2+4*M.Ji**2)); k=np.sqrt(k2)
print('effective omega_P (cm-1)',round(np.sum(w2)/np.sum(w2/wm)/cm,1),' g_b (meV)',round(k*M.Jb*M.wH,2))
def lat(dim):
    b=[('b',[1,1,0][:dim],M.Jb,k*M.Jb,'b'),('b2',[2,2,0][:dim],M.Jb2,0.0,'b'),('AC1',[1,0,0][:dim],M.Jd,k*M.Jd,'d'),('AC2',[0,1,0][:dim],M.Jd,k*M.Jd,'d')]
    P=[[.5,.5,0],[.5,-.5,0]]
    if dim==3: P=P+[[.5,0,.5]]; b+=[('AB1',[0,0,1],M.Ji,k*M.Ji,'i'),('AB2',[1,1,-1],M.Ji,k*M.Ji,'i')]
    return Lattice(P,b)
out={}
for T in [300,100,150,200,250,350,400]:
    r=solve_qp(lat(3),M.EH,T*M.kB,wm[2],Nk=16,dirs=(0,1,2),modesP=list(zip(wm,lam)))
    out[T]={a:r['dirs'][a]['mu']*M.units[a] for a in r['dirs']}; out[(T,'gam')]=r['gam']
    print('3D multimode',T,{a:round(v,2) for a,v in out[T].items()},'width',round(r['gam']*M.wH,1),flush=True)
    pickle.dump(out,open('rubmm.pkl','wb'))
