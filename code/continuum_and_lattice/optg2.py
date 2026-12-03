import numpy as np
from optgauss import tau, wtau, om, wom, A_from_Sigma, feynman_A
from fva import solve0, E0
def GF_exact(v,w): return (w/v)**2*tau+(v*v-w*w)/v**3*(1-np.exp(-v*tau))
def G_rel(A,M,AF,MF,GF):
    Rd=np.empty_like(om); x=om[1:]
    Rd[1:]=1/A[1:]-1/AF[1:]-(1/M-1/MF)/x**2; Rd[0]=Rd[1]
    G=GF+tau*(1/M-1/MF)
    G=G+2/np.pi*np.array([np.sum((1-np.cos(om*t))*Rd*wom) for t in tau])
    return G
def E_rel(A,G,AF,GF,EF,alpha):
    x=om[1:]
    d1=3/(2*np.pi)*np.sum((np.log(A[1:]/AF[1:])+x**2/A[1:]-x**2/AF[1:])*wom[1:])
    g=G.copy(); gf=GF.copy(); g[0]=gf[0]=1.0
    d2=alpha/np.sqrt(np.pi)*np.sum(np.exp(-tau)*(g**-0.5-gf**-0.5)*wtau)
    return EF+d1-d2
def solve_opt(alpha,it=25,mix=0.7,tol=2e-6,verbose=True):
    v,w,EF=solve0(alpha,(3.2+alpha/2,3)); AF,MF=feynman_A(v,w); GF=GF_exact(v,w)
    A,M,G=AF.copy(),MF,GF.copy(); E=EF; c=alpha/(3*np.sqrt(np.pi))
    for k in range(it):
        h=(tau/np.maximum(G,1e-300))**1.5; h[0]=1.0
        An,Mn=A_from_Sigma(h,c)
        A=mix*An+(1-mix)*A; M=mix*Mn+(1-mix)*M
        G=G_rel(A,M,AF,MF,GF); En=E_rel(A,G,AF,GF,EF,alpha)
        if verbose: print(k,En)
        if abs(En-E)<tol: E=En; break
        E=En
    return EF,E,G,GF,M,MF,v,w
if __name__=='__main__':
    import sys
    rows=[]
    for a in [float(x) for x in sys.argv[1].split(',')]:
        EF,E,G,GF,M,MF,v,w=solve_opt(a)
        rows.append((a,EF,E,M,MF)); print(a,EF,E,EF-E,M,MF,flush=True)
        np.save(f'optg_{a}.npy',dict(G=G,GF=GF,tau=tau,v=v,w=w,a=a),allow_pickle=True)
