import numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
import memB
from dressedP import solve as solveP
D=pickle.load(open('dense_P.pkl','rb')); TT=D['TT']; out=dict(D['d'])
for a in [0.25,1.0,2.0]:
    up={};warm=None
    for T in TT: m=memB.solve(a,1/T,warm=warm,quick=warm is not None); warm=m['rates']; up[T]=m
    dn={};warm=None
    for T in TT[::-1]: m=memB.solve(a,1/T,warm=warm,quick=warm is not None); warm=m['rates']; dn[T]=m
    for T in TT:
        m=up[T] if up[T]['F']<=dn[T]['F'] else dn[T]
        for g in [0.0,0.2,0.4,0.8]:
            r=solveP(a,T,gP=g,f_fixed=m['f_ret']); out[(a,g,T)]=dict(mu=r['mu'],mu_coh=r['mu_coh'],mu_inc=r['mu_inc'],mu_P=r['mu_P'],f=m['f_ret'])
    print('done',a,flush=True); pickle.dump(dict(TT=TT,d=out),open('dense_P.pkl','wb'))
