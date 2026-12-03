import numpy as np, warnings; warnings.filterwarnings("ignore")
from walks import c, binding, stat, J, w0, trial1, memwalk, opt
from scipy.optimize import minimize
def build(p,D=3):
    lam,lf,ka=np.exp(np.clip([p[0],p[2],p[3]],-12,4)); eps=float(np.clip(p[1],-5,14)); Vf=float(np.clip(p[4],-30,30))
    d=np.arange(-D,D+1); n=2*D+2; F=n-1
    V=np.concatenate([eps*np.abs(d)+2.0*d**2*(np.abs(d)>1),[Vf]])
    moves=[]  # (a,b,dx,base)
    for i in range(2*D+1):
        if i+1<2*D+1: moves+= [(i,i+1,+1,lam),(i+1,i,-1,lam)]
    # outer edges <-> free
    moves+=[(2*D,F,+1,lam),(F,2*D,-1,lam),(0,F,-1,lam),(F,0,+1,lam)]
    moves+=[(F,F,+1,lf),(F,F,-1,lf)]
    # capture/release (no move) between free and d=0
    moves+=[(F,D,0,ka),(D,F,0,ka)]
    rates=[(a,b,dx,base*np.exp(-(V[b]-V[a])/2)) for a,b,dx,base in moves]
    def M(q):
        A=np.zeros((n,n),complex)
        for a,b,dx,r in rates:
            A[a,b]+=r*np.exp(1j*q*dx); A[a,a]-=r
        return A
    pi=np.exp(-(V-V.min())); pi/=pi.sum()   # Gibbs measure: detailed balance with symmetric base rates
    cost=0.0
    for a in range(n):
        for e in (+1,-1):
            Lam=sum(r for (aa,b,dx,r) in rates if aa==a and dx==e)
            cost+=pi[a]*c(Lam) if Lam>0 else pi[a]*J
    return M,pi,cost
def tether2(p,g2):
    M,pi,cost=build(p); return -2*J+cost-g2*binding(M,pi)
def hermitian_check(p,q=1.3):
    M,pi,_=build(p); S=np.diag(np.sqrt(pi)); H=S@M(q)@np.linalg.inv(S)
    return np.abs(H-H.conj().T).max(), np.linalg.eigvals(M(q))
if __name__=="__main__":
    out=[]
    for aH in [0.25,0.5,1.0,1.5,1.75,2.0,2.5,3.0,4.0]:
        g2=2*aH
        E1=min(minimize(lambda p: trial1(np.exp(p[0]),g2),[x],method='Nelder-Mead').fun for x in [0.0,-g2])
        rm=opt(memwalk,[[0,0,0,0],[-2,2,-2,-6],[-3,3,-3,-10]],g2)
        rt=opt(tether2,[[0,0,0,-12,-25],[0,1,0,-1,0],[2,6,-3,-8,8],[2,9,-6,-10,14],[1,3,-1,-3,2],[0.5,2,0,0,-1]],g2)
        print(f"aH={aH} TrialI={E1:.5f} memory={rm.fun:.5f} reversible={rt.fun:.5f} params={np.round(rt.x,3)}",flush=True)
        out.append([aH,E1,rm.fun,rt.fun,*rt.x])
    np.savetxt('walks2.txt',out)
