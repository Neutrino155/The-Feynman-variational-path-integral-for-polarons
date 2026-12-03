from fva import *
import warnings; warnings.filterwarnings('ignore')
out={}
# Frohlich alpha=7, T=0
ws=np.logspace(np.log10(0.6),np.log10(6),45); vs=np.logspace(np.log10(1.2),np.log10(40),45)
Z=np.full((len(ws),len(vs)),np.nan)
for i,w in enumerate(ws):
    for j,v in enumerate(vs):
        if v>w*1.001: Z[i,j]=E0(v,w,7.0)
out['F']=(ws,vs,Z,solve0(7.0,(6,1.6)))
# parabolic Holstein 3D, gamma=1, beta=40 near transition
a=3.15; ws2=np.logspace(np.log10(0.5),np.log10(10),40); vs2=np.logspace(np.log10(1.0),np.log10(60),40)
Z2=np.full((len(ws2),len(vs2)),np.nan)
for i,w in enumerate(ws2):
    for j,v in enumerate(vs2):
        if v>w*1.001:
            try: Z2[i,j]=F_hol(v,w,a,1.0,40.0,3)
            except Exception: pass
mins=[solve_hol(a,1.0,40.0,3,x0) for x0 in [(6.0,5.8),(20,1.2)]]
out['H']=(ws2,vs2,Z2,mins,a)
np.save('land.npy',out,allow_pickle=True); print(out['F'][3], mins)
