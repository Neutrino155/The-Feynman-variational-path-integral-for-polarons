import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import numpy as np
if __name__!="__main__": pass
import tl, dressed
from tl import Wp, dO
CHI={(0.25,0.5):1.588,(0.25,1.0):1.2711,(0.25,2.0):0.833,(1.0,0.5):1.1003,(1.0,1.0):0.9297,(1.0,2.0):0.6754,(2.0,0.5):0.678,(2.0,1.0):0.5931,(2.0,2.0):0.5111}
def W_tau(resig,tau,beta):
    t=tau[:,None]; x=Wp[None,:]
    num=1-np.exp(-x*t)-np.exp(-x*(beta-t))+np.exp(-x*beta)
    return (2/np.pi*num/(1-np.exp(-x*beta))/x*dO)@resig
if __name__=="__main__":
    out={}
    for key,c in CHI.items():
        a,T=key; d=np.load(ROOT+f'/pimc/prod_{a}_{T}.npy',allow_pickle=True).item(); Wd=d['W'].mean(0); tau=d['tau']; beta=d['beta']
        rA=tl.solve(a,T); WA=W_tau(rA['resig'],tau,beta)
        rB=dressed.solve(a,T,chi_target=c); WB=W_tau(rB['resig'],tau,beta)
        dA=np.max(np.abs(WA/Wd-1)); dB=np.max(np.abs(WB/Wd-1))
        out[key]=dict(muA=rA['mu'],muB=rB['mu'],devA=dA,devB=dB,WA=WA,WB=WB,Wex=Wd,tau=tau,chiB=rB['chi_tot'],fB=rB['f']/rB['g'],muB_inc=rB['mu_inc'])
        print(a,T,'| A undressed: mu',round(rA['mu'],3),'dev',round(dA,3),'| B dressed+memory chi0: mu',round(rB['mu'],3),'(inc',round(rB['mu_inc'],3),') dev',round(dB,3),'chi',round(rB['chi_tot'],3),flush=True)
    np.save('bench4.npy',out,allow_pickle=True)
    