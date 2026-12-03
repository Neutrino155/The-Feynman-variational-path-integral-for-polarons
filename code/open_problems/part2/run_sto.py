from ebmulti import *
import sys
T=float(sys.argv[1]); beta=98.7/(T*0.0861733)
cases={'3branch':[(0.013,21.2/98.7),(0.414,58.4/98.7),(1.578,1.0)],'lumped':[(2.005,1.0)],'dominant':[(1.578,1.0)]}
Vs=np.concatenate([np.linspace(0.1,2.0,12),np.linspace(2.3,5,8)])
out={k:scan(br,beta,Vs,k) for k,br in cases.items()}
json.dump(out,open(f'sto_{int(T)}.json','w'))
