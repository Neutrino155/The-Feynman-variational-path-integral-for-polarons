import numpy as np
from scipy.integrate import quad
# T=0 optimal Gaussian (Frohlich).  Units hbar=m=omega0=1.
# grids
s=np.linspace(0,np.sqrt(60),12001); tau=s**2; tau[0]=1e-12          # tau grid, dense near 0
wtau=2*s*np.gradient(s); wtau[0]=0.0
om=np.concatenate([np.linspace(0,30,6000,endpoint=False),np.logspace(np.log10(30),np.log10(20000),3000)])
wom=np.gradient(om)
def G_from_A(A,M):
    # G(tau) = tau/M + (2/pi) int (1-cos w tau) R(w) dw ,  R = 1/A - 1/(M w^2)
    R=np.empty_like(om); R[1:]=1/A[1:]-1/(M*om[1:]**2); R[0]=R[1]
    G=np.empty_like(tau)
    from scipy.special import sici
    Om=om[-1]; Rtail=R[-1]*Om**2      # R ~ Rtail/w^2 beyond grid
    for i in range(0,len(tau)):
        t=tau[i]
        tail=Rtail*((1-np.cos(Om*t))/Om + t*(np.pi/2-sici(Om*t)[0]))
        G[i]=t/M+2/np.pi*(np.sum((1-np.cos(om*t))*R*wom)+tail)
    return G
def A_from_Sigma(Sig_h,c):
    # Sigma(tau)= c e^{-tau} tau^{-3/2} h(tau);  split h = 1 + (h-1)
    part1=4*c*np.sqrt(np.pi)*np.real(np.sqrt(1-1j*om)-1)
    f=c*np.exp(-tau)*tau**-1.5*(Sig_h-1)       # regular (h-1 ~ tau)
    f[0]=0
    part2=np.array([2*np.sum(f*(1-np.cos(w*tau))*wtau) if w<3000 else 2*np.sum(f*wtau) for w in om])
    D=part1+part2                                   # Sigma0 - Sigma(w)
    M=1+np.sum(c*np.exp(-tau)*tau**0.5*Sig_h*wtau)  # 1 + int tau^2 Sigma
    return om**2+D, M
def energy(A,G,alpha):
    x=om[1:]; a=A[1:]
    t1=3/(2*np.pi)*np.sum((np.log(a/x**2)-1+x**2/a)*wom[1:])
    t2=alpha/np.sqrt(np.pi)*np.sum(np.exp(-tau)*G**-0.5*wtau)
    return t1-t2
def feynman_A(v,w): return om**2*(om**2+v**2)/(om**2+w**2), v*v/w/w
def solve_opt(alpha,v,w,it=60,mix=0.5,tol=1e-7):
    A,M=feynman_A(v,w); G=G_from_A(A,M); E=energy(A,G,alpha); hist=[E]
    c=alpha/(3*np.sqrt(np.pi))
    for k in range(it):
        h=(tau/G)**1.5; h[0]=1.0
        An,Mn=A_from_Sigma(h,c)
        A=mix*An+(1-mix)*A; M=mix*Mn+(1-mix)*M
        G=G_from_A(A,M); En=energy(A,G,alpha); hist.append(En)
        if abs(En-E)<tol: break
        E=En
    return E,G,A,M,hist
if __name__=='__main__':
    from fva import solve0, E0
    v,w,EF=solve0(3.0,(3.4,2.6))
    A,M=feynman_A(v,w); G=G_from_A(A,M)
    Gex=(w/v)**2*tau+(v*v-w*w)/v**3*(1-np.exp(-v*tau))
    print('G check max err',np.max(np.abs(G-Gex)[tau<40]),' E num',energy(A,G,3.0),' E Feynman',EF)
