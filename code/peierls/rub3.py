import numpy as np, pickle
from rub import *
TK=[100,150,200,250,300,350,400]; out={}
for lab,gp in [('full',gP),('half',gP/np.sqrt(2)),('holstein',0.0)]:
    for Tk in TK:
        r=solve(aH,Tk*kB,gP=gp,wP=wP,J=J,tmax=600.0,dt=0.02)
        out[(lab,Tk)]=dict(mu=r['mu'],coh=r['mu_coh'],inc=r['mu_inc'],P=r['mu_P'],f=r['f'],g=r['g'],Jt=r['Jt'],spec=(r['Om'],r['sc'],r['si']) if Tk in (150,300) else None)
        print(lab,Tk,round(r['mu']*mu_unit,2),'cm2/Vs  coh/inc/assist',round(r['mu_coh'],3),round(r['mu_inc']-r['mu_P'],4),round(r['mu_P'],4),'iters',r['iters'],flush=True)
        pickle.dump(out,open('rub.pkl','wb'))
