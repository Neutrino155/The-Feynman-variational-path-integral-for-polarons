from fva import *; from style import *
hbar=1.054571817e-34; kB=1.380649e-23; e=1.602176634e-19; me=9.1093837e-31
fj=np.array([4.02,3.89,3.53,2.76,2.44,2.25,2.08,2.03,1.57,1.02,1.00,0.997,0.920,0.801,0.574])
aj=np.array([0.0340,0.00285,0.0308,0.0228,0.336,0.465,0.505,0.142,0.161,0.162,0.0912,0.141,0.182,0.0395,0.349])
fref=1.62; w0=2*np.pi*fref*1e12; Eu=hbar*w0/e*1e3
res={}
for car,m in [('e',0.12),('h',0.15)]:
    s=np.sqrt(m/0.12); modes=[(a*s,f/fref) for a,f in zip(aj,fj)]; atot=sum(a for a,_ in modes)
    single=[(atot,1.0)]
    Ts=np.array([5,10,20,40,60,80,100,150,200,250,300,350,400.]); rows=[]
    xs=(5.5/fref,4.2/fref); xm=xs
    for T in Ts:
        b=hbar*w0/(kB*T)
        vs,ws,Fs=solve_multi(b,single,xs); xs=(vs,ws)
        vm,wm,Fm=solve_multi(b,modes,xm); xm=(vm,wm)
        mus=mu_contour(vs,ws,b,single,X=max(300,10*b),dx=0.002)*e/(m*me*w0)*1e4
        mum=mu_contour(vm,wm,b,modes,X=max(300,10*b),dx=0.002)*e/(m*me*w0)*1e4
        rows.append((T,vs*fref,ws*fref,Fs*Eu,mus,vm*fref,wm*fref,Fm*Eu,mum))
        print(car,T,np.round(rows[-1],2),flush=True)
    b=60.0; v0,w0_,E0=solve_multi(b,single,(5.5/fref,4.2/fref)); v1,w1,E1=solve_multi(b,modes,(5.5/fref,4.2/fref))
    print(car,'alpha',atot,'0K single',v0*fref,w0_*fref,E0*Eu,'multi',v1*fref,w1*fref,E1*Eu)
    res[car]=dict(alpha=atot,rows=np.array(rows),E0=(E0*Eu,E1*Eu),vw0=(v0,w0_,v1,w1))
np.save('mapi.npy',res,allow_pickle=True)
