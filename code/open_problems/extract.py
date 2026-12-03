import sys,numpy as np; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from parse import markers
f1='cond-mat_0603219/fig1.eps'; f2='cond-mat_0603219/fig2.eps'
m1=markers(f1); m2=markers(f2)
D={}
cal1=[(312,106.2,0,159/0.02),(1389,70.9,0,127/0.05),(2466,47.3,0,231/0.1),(3544,47.2,0,127/0.05)]
sets1=[[0],[1],[2],[3,4]]
for a,cal,ss in zip([1.0,5.25,6.5,8.0],cal1,sets1):
    P=np.vstack([m1[i] for i in ss]); x0,sx,xoff,sy=cal
    D[a]=np.c_[xoff+(P[:,0]-x0)/sx,(P[:,1]-227)/sy]
cal2={8.5:(227,67.2,0,160/0.05,[5,6]),13.0:(1663,24.6,10,222.6/0.05,[0,1]),15.0:(2381,19.68,15,222.6/0.05,[2,3])}
for a,(x0,sx,xoff,sy,ss) in cal2.items():
    P=np.vstack([m2[i] for i in ss]); D[a]=np.c_[xoff+(P[:,0]-x0)/sx,(P[:,1]-227)/sy]
for a in D:
    d=D[a]; d=d[np.argsort(d[:,0])]; D[a]=d
    i=np.argmax(d[:,1]); print(a,len(d),'peak',d[i],'area',(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(d[:,1],d[:,0]))
np.savez('dmc_defilippis2006.npz',**{str(k):v for k,v in D.items()})
