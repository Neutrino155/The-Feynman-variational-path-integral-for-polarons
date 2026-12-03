from fva import *
hbar=1.054571817e-34; kB=1.380649e-23; e=1.602176634e-19; me=9.1093837e-31
a=0.586; g=0.178; f=5.768; w0=2*np.pi*f*1e12; m=0.144; conv=e/(m*me*w0)*1e4; Eu=hbar*w0/e*1e3
Ts=np.array([50,75,100,130,160,200,250,300,350,400.]); rows=[]; xh=(3.5,3); xf=(3.5,3)
for T in Ts:
    b=hbar*w0/(kB*T)
    vh,wh,Fh=solve_hol(a,g,b,3,xh); xh=(vh,wh); vf,wf,Ff=solveT(a,b,xf); xf=(vf,wf)
    mh=mu_holstein(vh,wh,b,a,g)*conv; mf=mu_contour(vf,wf,b,[(a,1.0)])*conv
    R=lambda v,w: np.sqrt(3*v/(2*(v*v-w*w)))
    r0=np.sqrt(hbar/(m*me*w0))*1e10
    rows.append((T,vh*f,wh*f,Fh*Eu,mh,R(vh,wh)*r0,vf*f,wf*f,Ff*Eu,mf,R(vf,wf)*r0)); print(np.round(rows[-1],2),flush=True)
v0h,w0h,E0h=solve_hol(a,g,40.0,3,(3.5,3)); v0f,w0f,E0f=solve0(a,(3.1,2.9))
print('0K Hol',v0h*f,w0h*f,E0h*Eu,'Fro',v0f*f,w0f*f,E0f*Eu)
np.save('rubrene.npy',dict(rows=np.array(rows),E0=(E0h*Eu,E0f*Eu),vw0=(v0h*f,w0h*f,v0f*f,w0f*f)),allow_pickle=True)
