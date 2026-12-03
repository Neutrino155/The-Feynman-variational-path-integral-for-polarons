import numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
import memB, dressed
D=pickle.load(open('dense_ret.pkl','rb')); TT=D['TT']; r=D['d']; a=1.0
up={}; warm=None
for T in TT:
    m=memB.solve(a,1/T,warm=warm,quick=warm is not None); warm=m['rates']; up[T]=m
dn={}; warm=None
for T in TT[::-1]:
    m=memB.solve(a,1/T,warm=warm,quick=warm is not None); warm=m['rates']; dn[T]=m
for T in TT:
    m=up[T] if up[T]['F']<=dn[T]['F'] else dn[T]
    old=r[(a,T)]['f_ret']/r[(a,T)]['g']
    if abs(m['f_ret']/r[(a,T)]['g']-old)>1e-3:
        rr=dressed.solve(a,T,chi_target=m['chi0'],f_fixed=m['f_ret']); r[(a,T)]['mu_ret']=rr['mu']; r[(a,T)]['f_ret']=m['f_ret']
    print(round(T,3),'F up',round(up[T]['F'],5),'down',round(dn[T]['F'],5),'f/g',round(old,3),'->',round(m['f_ret']/r[(a,T)]['g'],3),flush=True)
pickle.dump(dict(TT=TT,d=r),open('dense_ret.pkl','wb'))
