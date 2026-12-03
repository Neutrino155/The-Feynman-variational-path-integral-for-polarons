import numpy as np
wH=149.9; Jb,Jd,Ji,Jb2=134.0/wH,28.9/wH,4.1/wH,-10.7/wH
kT=300*8.617e-2/wH; beta=1/kT
# (1) two-molecule (A,C) herringbone layer: rectangular cell b x c, k_b in [-pi,pi) (units 1/b), k_c in [-pi,pi) (units 1/c)
N=200; k=2*np.pi*(np.arange(N)+0.5)/N-np.pi; KB,KC=np.meshgrid(k,k,indexing='ij')
d=-2*Jb*np.cos(KB)-2*Jb2*np.cos(2*KB); o=-4*Jd*np.cos(KB/2)*np.cos(KC/2)
bands2=[d+o,d-o]
# velocities by analytic derivative
vb=[2*Jb*np.sin(KB)+4*Jb2*np.sin(2*KB)+s*2*Jd*np.sin(KB/2)*np.cos(KC/2) for s in (1,-1)]
vc=[s*2*Jd*np.cos(KB/2)*np.sin(KC/2) for s in (1,-1)]
E=np.concatenate([b.ravel() for b in bands2]); VB=np.concatenate([v.ravel() for v in vb]); VC=np.concatenate([v.ravel() for v in vc])
w=np.exp(-beta*(E-E.min())); w/=w.sum()
print('2-molecule herringbone: <vb^2> b^2 =',round(np.sum(w*VB**2)*7.19**2,4),' <vc^2> c^2 =',round(np.sum(w*VC**2)*14.43**2,4),' ratio',round(np.sum(w*VB**2)*7.19**2/(np.sum(w*VC**2)*14.43**2),3))
# (2) single-band centred lattice: kappa1=(kb+kc)/2, kappa2=(kb-kc)/2 over the primitive zone
k1,k2=np.meshgrid(k,k,indexing='ij'); KB1=k1+k2; KC1=k1-k2
e1=-2*Jb*np.cos(KB1)-2*Jb2*np.cos(2*KB1)-2*Jd*(np.cos(k1)+np.cos(k2))
vb1=2*Jb*np.sin(KB1)+4*Jb2*np.sin(2*KB1)+Jd*(np.sin(k1)+np.sin(k2)); vc1=Jd*(np.sin(k1)-np.sin(k2))
w1=np.exp(-beta*(e1-e1.min())); w1/=w1.sum()
print('single-band centred lattice: ratio',round(np.sum(w1*vb1**2)*7.19**2/(np.sum(w1*vc1**2)*14.43**2),3))
# band equivalence: is the + band at k equal to the single band unfolded? compare sorted spectra
print('max |sorted spectra difference| (meV):',round(np.max(np.abs(np.sort(E)-np.sort(np.concatenate([e1.ravel(),e1.ravel()]))))*wH*0+np.max(np.abs(np.sort(E)[::2]-np.sort(e1.ravel())))*wH,4))
