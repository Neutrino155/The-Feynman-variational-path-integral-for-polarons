import numpy as np, time, sys
from heom import run
def niba_damped(J,g2,T,gam,tmax=400,N=400001):
    n=1/np.expm1(1/T); t=np.linspace(0,tmax,N); dt=t[1]-t[0]
    C=g2*((n+1)*np.exp(-(gam+1j)*t)+n*np.exp(-(gam-1j)*t))
    # I(t)=2 int_0^t (t-v) C(v) dv = 2[t*int C - int v C]
    c0=np.concatenate([[0],np.cumsum((C[1:]+C[:-1])/2*dt)]); c1=np.concatenate([[0],np.cumsum(((t*C)[1:]+(t*C)[:-1])/2*dt)])
    I=2*(t*c0-c1)
    slope=2*np.imag(c0[-1])          # linear growth of Im I
    Q=I-1j*slope*t
    return 2*J**2*(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(np.real(np.exp(-Q)),t)
if __name__=='__main__':
    g2,T,gam,L=float(sys.argv[1]),float(sys.argv[2]),0.1,int(sys.argv[4])
    for J in [float(x) for x in sys.argv[3].split(',')]:
        t0=time.time()
        ts,rs,N=run(J,g2,T,gam,L,np.array([[1,0],[0,0]],complex),float(sys.argv[5]),0.01)
        d=np.real(rs[:,0,0]-rs[:,1,1]); m=(ts>0.3*ts[-1])
        W=-np.polyfit(ts[m],np.log(np.abs(d[m])),1)[0]/2
        print('J',J,'W_HEOM',round(W,6),'W_NIBA',round(niba_damped(J,g2,T,gam),6),'N',N,'t',round(time.time()-t0),flush=True)
