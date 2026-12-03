import numpy as np, pickle
from dressedP import solve
b=pickle.load(open('memB_best.pkl','rb'))
Ts=sorted(T for (a,T) in b if a==0.25); fr=[b[(0.25,T)]['f_ret'] for T in Ts]
out={}
for wP in [0.5,1.0,2.0]:
    for T in [0.35,0.5,0.7,1.0,1.4,2.0]:
        f=np.interp(np.log(T),np.log(Ts),fr); r=solve(0.25,T,gP=0.8,wP=wP,f_fixed=f); out[(wP,T)]=r['mu']
    print(wP,[round(out[(wP,T)],3) for T in [0.35,0.5,0.7,1.0,1.4,2.0]],flush=True)
pickle.dump(out,open('wPret.pkl','wb'))
