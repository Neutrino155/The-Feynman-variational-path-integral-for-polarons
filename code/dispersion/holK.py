import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np
from scipy.optimize import minimize
def E_mer(f,g,J,K):
    prof=np.concatenate([[0],f[:0:-1],f,[0]]); S=np.sum(np.diff(prof)**2)
    return f[0]**2+2*np.sum(f[1:]**2)-2*g*f[0]-2*J*np.cos(K)*np.exp(-S/2)
def disp(alpha,J=1.0,L=4,Ks=None):
    g=np.sqrt(2*alpha*J); Ks=np.linspace(0,np.pi,25) if Ks is None else Ks; out=[]; p=None
    for K in Ks:
        best=None
        starts=[p] if p is not None else []
        starts+=[np.array([g]+[0]*(L-1)),np.array([0.3*g]+[0.1*g]*(L-1)),np.array([0.05*g]+[0.0]*(L-1))]
        for s in starts:
            r=minimize(lambda f:E_mer(f,g,J,K),s,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=4000))
            if best is None or r.fun<best.fun: best=r
        p=best.x; out.append(best.fun)
    return Ks,np.array(out)
if __name__=='__main__':
    for a in [0.5,1.5,2.5]:
        e=np.load(ROOT+f'/continuum_and_lattice/edK_{a}.npy'); K,E=e[:,0],e[:,1]
        Ks,Em=disp(a,Ks=K)
        print(a,'K',np.round(K,2),'\n  ED  E+2',np.round(E,4),'\n  Merrifield',np.round(Em+2,4))
        m_ed=2*(1-np.cos(K[1]))/(E[1]-E[0]); m_m=2*(1-np.cos(K[1]))/(Em[1]-Em[0]); print('  mass (lowest K): ED',round(m_ed,2),'variational',round(m_m,2))
