import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np
from scipy.optimize import minimize
N=256; q=2*np.pi*np.arange(N)/N
def energy(f,g,J,K):
    n=f*f; A=np.sum(n*(1-np.cos(q))); B=np.sum(n*np.sin(q))
    return np.sum(n)-2*g/np.sqrt(N)*np.sum(f)-2*J*np.exp(-A)*np.cos(K-B)
def solveK(g,J,K,f0=None,it=4000,mix=0.2):
    best=None
    for start in ([f0] if f0 is not None else [])+[np.full(N,g/np.sqrt(N)),np.full(N,0.2*g/np.sqrt(N))]:
        f=start.copy()
        for k in range(it):
            n=f*f; A=np.sum(n*(1-np.cos(q))); B=np.sum(n*np.sin(q))
            den=1+2*J*np.exp(-A)*(np.cos(K-B)-np.cos(K-B-q))
            if np.any(den<=0.02): den=np.maximum(den,0.02)
            new=g/np.sqrt(N)/den
            if np.max(np.abs(new-f))<1e-12: f=new; break
            f=(1-mix)*f+mix*new
        E=energy(f,g,J,K)
        if best is None or E<best[0]: best=(E,f)
    return best
def disp(alpha,Ks,J=1.0):
    g=np.sqrt(2*alpha*J); f=None; E=[]
    for K in Ks:
        e,f=solveK(g,J,K,f); E.append(e)
    E=np.array(E); return np.minimum(E,E[0]+1.0), E
if __name__=='__main__':
    for a in [0.5,1.5,2.5]:
        e=np.load(ROOT+f'/continuum_and_lattice/edK_{a}.npy'); K,Eed=e[:,0],e[:,1]
        Eb,Eraw=disp(a,K)
        print(a,'\n ED  ',np.round(Eed,4),'\n Toyo',np.round(Eb+2,4))
        print('  mass (lowest K): ED',round(2*(1-np.cos(K[1]))/(Eed[1]-Eed[0]),2),'variational',round(2*(1-np.cos(K[1]))/(Eb[1]-Eb[0]),2))
