import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from tf import *
import json
s,ws=grid(1600,400001)
out={}
from functools import lru_cache
@lru_cache(maxsize=None)
def _vw(alpha,b): return tuple(vw(alpha,b))
def vwc(alpha,b): return _vw(alpha,round(float(b),6))
for alpha in [1,3]:
  for beta in [1.0,3.0]:
    v,w=vw(alpha,beta)
    Vs=np.linspace(0.1,3,30)
    rows=[]
    for V in Vs:
        F0,P0=force_power(V,alpha,v,w,beta,beta,s,ws); P0=-P0
        def h(Te):
            vv,ww=vwc(alpha,1/Te)
            F,P=force_power(V,alpha,vv,ww,beta,1/Te,s,ws); return -P-V*F
        Ts=1/beta*np.array([0.3,0.5,0.7,0.85,1,1.2,1.5,2,3,5,8,12,20,35,60,100,200,400,1000])
        hv=[h(T) for T in Ts]
        Te=np.nan
        roots=[]
        for i in range(len(Ts)-1):
            if hv[i]*hv[i+1]<0: roots.append(i)
        for i in roots[:1]:
            if True:
                Te=brentq(h,Ts[i],Ts[i+1],xtol=1e-4*Ts[i]); break
        F1=force_power(V,alpha,*vwc(alpha,1/Te),beta,1/Te,s,ws)[0] if np.isfinite(Te) else np.nan
        rows.append([V,F0,P0,Te,F1,len(roots)])
        print(alpha,beta,f"V={V:.2f} F_TF={F0:.4f} P/VF={P0/(V*F0):.3f} Te={Te:.3f} F_EB={F1:.4f}",flush=True)
    out[f"{alpha}_{beta}"]=dict(v=v,w=w,rows=rows)
json.dump(out,open('eb_reopt.json','w'))
