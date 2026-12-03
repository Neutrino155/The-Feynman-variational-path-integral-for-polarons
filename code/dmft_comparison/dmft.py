import numpy as np
# Single-polaron DMFT for the Holstein model on a 3D cubic lattice. Units: hbar=omega0=1, a=1.
class Lattice:
    def __init__(self,J,Nk=96,nbins=1200):
        k=2*np.pi*(np.arange(Nk)+0.5)/Nk; c=np.cos(k); s=np.sin(k)
        e1=-2*J*c
        eps=(e1[:,None,None]+e1[None,:,None]+e1[None,None,:]).ravel()
        vx2=np.broadcast_to((2*J*s[:,None,None])**2,(Nk,Nk,Nk)).ravel()
        W=6*J; self.edges=np.linspace(-W,W,nbins+1); self.e=0.5*(self.edges[1:]+self.edges[:-1]); de=self.edges[1]-self.edges[0]
        self.rho=np.histogram(eps,self.edges)[0]/len(eps)/de
        self.phi=np.histogram(eps,self.edges,weights=vx2)[0]/len(eps)/de
        self.de=de; self.J=J
    def Gloc(self,z,Sig):
        return np.sum(self.rho[None,:]*self.de/(z[:,None]-self.e[None,:]-Sig[:,None]),axis=1)
class DMFT:
    def __init__(self,J,g2,T,K=20,wmin=None,wmax=None,eta=0.02,Nk=96):
        self.L=Lattice(J,Nk); self.g=np.sqrt(g2); self.g2=g2; self.T=T; self.beta=1/T if T>0 else np.inf
        self.K=K; dw=1.0/K
        wmin=wmin if wmin is not None else -6*J-g2-6
        wmax=wmax if wmax is not None else 6*J+6
        self.w=np.arange(wmin,wmax+dw/2,dw); self.z=self.w+1j*eta; self.eta=eta
        nB=1/np.expm1(self.beta) if T>0 else 0.0
        self.nmax=int(min(60,max(0,nB*6+6))) if T>0 else 0
        P=np.exp(-self.beta*np.arange(self.nmax+1)) if T>0 else np.array([1.0]); self.P=P/P.sum()
        self.M=int(self.nmax+g2+8*np.sqrt(g2+1)+10)
        self.pad=(self.M+2)*K
        self.Delta=np.zeros(len(self.w)+2*self.pad,complex)
        # initial: Delta from free lattice (Sigma=0)
        zp=self.zpad(); 
        Gl=self.L.Gloc(zp,np.zeros_like(zp)); self.Delta=zp-1/Gl
    def zpad(self):
        dw=1.0/self.K; n=len(self.w)+2*self.pad
        wp=self.w[0]-self.pad*dw+dw*np.arange(n); return wp+1j*self.eta
    def impurity(self):
        zp=self.zpad(); N=len(self.w); G=np.zeros(N,complex)
        for n,Pn in enumerate(self.P):
            if Pn<1e-10: continue
            # a_m(z) = z+(n-m) - Delta(z+(n-m))  evaluated on central window
            def a(m):
                sh=(n-m)*self.K; i0=self.pad+sh
                return zp[i0:i0+N]-self.Delta[i0:i0+N]
            # upward fraction from M down to n+1
            Cup=np.zeros(N,complex)
            for m in range(self.M,n,-1):
                Cup=1.0/(a(m)-self.g2*(m+1)*Cup) if m<self.M else 1.0/a(m)
            Cdn=np.zeros(N,complex)
            for m in range(0,n):
                Cdn=1.0/(a(m)-self.g2*m*Cdn) if m>0 else 1.0/a(m)
            up=self.g2*(n+1)*Cup if n<self.M else 0
            dn=self.g2*n*Cdn if n>0 else 0
            G+=Pn/(a(n)-up-dn)
        return G
    def solve(self,it=200,mix=0.5,tol=1e-6,verbose=False):
        N=len(self.w); zc=self.z
        for k in range(it):
            Gimp=self.impurity()
            Dc=self.Delta[self.pad:self.pad+N]
            Sig=zc-Dc-1/Gimp
            Gl=self.L.Gloc(zc,Sig)
            Dnew=zc-Sig-1/Gl
            err=np.max(np.abs(Dnew-Dc))
            self.Delta[self.pad:self.pad+N]=mix*Dnew+(1-mix)*Dc
            # outside window: keep free-lattice tail scaled (leave)
            if verbose and k%10==0: print(k,err,flush=True)
            if err<tol: break
        self.Sig=Sig; self.Gloc=Gl; self.err=err; self.iters=k
        return self
    def A_eps(self):
        return -1/np.pi*np.imag(1/(self.z[:,None]-self.L.e[None,:]-self.Sig[:,None]))
    def Ak(self,eps):
        return -1/np.pi*np.imag(1/(self.z-eps-self.Sig))
    def ground_energy(self,eps=None):
        A=self.Ak(-6*self.L.J if eps is None else eps); w=self.w
        loc=np.where((A[1:-1]>A[:-2])&(A[1:-1]>=A[2:])&(A[1:-1]>1e-7*A.max()))[0]+1
        j=loc[0]; y0,y1,y2=A[j-1],A[j],A[j+1]; d=0.5*(y0-y2)/(y0-2*y1+y2)
        return w[j]+d*(w[1]-w[0])
    def cutoff(self):
        E0=self.ground_energy(); return (self.w>E0-8*self.eta)
    def mobility(self):
        if self.T<=0: return np.inf
        A=self.A_eps(); w=self.w; dw=w[1]-w[0]; b=self.beta
        Aloc=-np.imag(self.Gloc)/np.pi
        m=self.cutoff(); wt=np.where(m,np.exp(-b*(w-w[m][0])),0.0)
        Ze=np.sum(wt*Aloc)*dw
        I=np.sum(wt[:,None]*A**2*self.L.phi[None,:]*self.L.de)*dw
        return np.pi*b*I/Ze
    def sigma(self,Om_list):
        A=self.A_eps(); w=self.w; dw=w[1]-w[0]; b=self.beta
        Aloc=-np.imag(self.Gloc)/np.pi; m=self.cutoff(); wt=np.where(m,np.exp(-b*(w-w[m][0])),0.0); Ze=np.sum(wt*Aloc)*dw
        out=[]
        for Om in Om_list:
            s=int(round(Om/dw))
            if s==0: out.append(self.mobility()); continue
            A1=A[:-s]; A2=A[s:]; f=(wt[:-s]-wt[s:])/Om
            out.append(np.pi*np.sum(f[:,None]*A1*A2*self.L.phi[None,:]*self.L.de)*dw/Ze)
        return np.array(out)
if __name__=='__main__':
    import time
    J=1.0
    for aH in [0.2,1.0,2.0]:
        g2=6*J*aH; t0=time.time()
        d=DMFT(J,g2,0.0).solve()
        print('alpha_H',aH,'E0+6J',round(d.ground_energy()+6*J,4),'iters',d.iters,'err',d.err,'t',round(time.time()-t0,1),'M',d.M,flush=True)
