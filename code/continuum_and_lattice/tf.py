import numpy as np
from scipy.special import erf
from fva import solveT, tgrid, Gt_real, ImSigma_froh
def E_of_V(V,v,w,beta,alpha,Tmax=400,dt=0.004):
    t,wt=tgrid(Tmax,dt); G=Gt_real(t,v,w,beta); D=np.cosh(beta/2-1j*t)/np.sinh(beta/2)
    out=[]
    for VV in np.atleast_1d(V):
        a=VV*t; sq=np.sqrt(2*G); x=a/sq
        K=np.where(np.abs(x)<1e-3, 4/(3*np.sqrt(np.pi))*a/(2*G)**1.5,
                   erf(x)/np.maximum(a,1e-300)**2-2*np.exp(-x**2)/(np.maximum(a,1e-300)*np.sqrt(np.pi)*sq))
        out.append(-2*np.sum(np.imag(D*np.sqrt(2)*alpha/2*K)*wt))
    return np.array(out)
if __name__=='__main__':
    for a,b in [(1.0,1.0),(3.0,1.0)]:
        v,w,_=solveT(a,b,(4,3))
        E=E_of_V([1e-3,1e-2],v,w,b,a)
        print(a,b,'slope',E/np.array([1e-3,1e-2]),' Gamma0 contour',ImSigma_froh(0,v,w,b,[(a,1.0)]))
