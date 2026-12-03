import numpy as np, warnings; warnings.filterwarnings('ignore')
from timing import t1
for a in [0.25,1.0,2.0,4.0]:
    fs=[]
    for T in np.geomspace(0.1,10,20):
        F,chi,f,k=t1(a,T); fs.append(f/np.sqrt(2*a))
    print(a,' '.join(f'{x:.2f}' for x in fs),flush=True)
