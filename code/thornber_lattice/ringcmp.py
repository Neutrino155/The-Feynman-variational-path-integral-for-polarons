import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np, sys
import memB, dressed
from tl import Wp, dO
def mem_ring(a,beta,N):
    memB.Nq=N; memB.q=2*np.pi*np.arange(N)/N
    return memB.solve(a,beta)
def var_ring(a,T,N):
    m=mem_ring(a,1/T,N)
    r=dressed.solve(a,T,chi_target=m['chi0'],Nring=N)
    return m,r
if __name__=='__main__':
    a=float(sys.argv[1]); N=int(sys.argv[2]); out={}
    ed=np.load(ROOT+f'/exact_1d/ed_{a}_{N}_{sys.argv[3]}.npy',allow_pickle=True).item()
    for beta in [2.0,1.0,0.5]:
        T=1/beta; m,r=var_ring(a,T,N); e=ed[beta]
        out[T]=dict(Fvar=m['F'],chi_var=m['chi0'],resig=r['resig'],mu=r['mu'],Fex=e['F'],chi_ex=e['kin'],D=e['D'],Om=e['Om'],wt=e['wt'])
        print(a,N,'T',T,'F: memory-walk bound',round(m['F'],4),'exact',round(e['F'],4),'| chi0 var',round(m['chi0'],4),'exact',round(e['kin'],4),flush=True)
    np.save(f'ring_{a}_{N}.npy',out,allow_pickle=True)
