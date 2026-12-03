from fva import *; import sys
n=int(sys.argv[1]); g=1.0; beta=40.0
al=np.linspace(0.1,12,40); rows=[]
for a in al:
    best=None
    for w in [0.6,1.0,1.5,2.5,4,6,9]:
        for r in [1.02,1.3,2,4,8,16]:
            try: f=F_hol(w*r,w,a,g,beta,n)
            except Exception: continue
            if np.isfinite(f) and (best is None or f<best[0]): best=(f,w*r,w)
    v,w,F_=solve_hol(a,g,beta,n,(best[1],best[2])); rows.append((a,v,w,F_))
np.save(f'hol_n{n}.npy',np.array(rows)); print(n,'done',rows[0],rows[-1])
