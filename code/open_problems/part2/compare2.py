import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=np.load('dmc_defilippis2006.npz')
def fwhm(x,y):
    i=np.argmax(y); h=y[i]/2; l=i; r=i
    while l>0 and y[l]>h: l-=1
    while r<len(y)-1 and y[r]>h: r+=1
    return x[r]-x[l]
def og(a,Om):
    s=[]
    for p in ('1.500','1.550'):
        r=json.load(open(f'rot_{a}_{p}.json')); s.append(np.interp(Om,np.array(r['nu']),np.array(r['resig'])))
    e1,e2=np.pi/2-1.5,np.pi/2-1.55
    return s[1]+(s[1]-s[0])*e2/(e1-e2), s[1]      # linear extrapolation to eps=0, and raw eps=0.021
alphas=[1.0,5.25,6.5,8.0]
fig,ax=plt.subplots(1,4,figsize=(12,3)); rows=[]
for k,a in enumerate(alphas):
    S=json.load(open(f'spec_{a}.json')); Om=np.array(S['Om']); d=D[str(a)]
    m=(d[:,0]>0.5); x,y=d[m,0],d[m,1]
    ax[k].plot(x,y,'o',mfc='none',ms=3,color='k',label='DiagMC')
    curves=[('FHIP/DSG',np.array(S['fhip']),'C0','-')]
    if a!=8.0: curves.append(('Thornber SC (real time)',np.array(S['sc']),'C3','--'))
    ext,raw=og(a,Om); curves.append(('optimal Gaussian, continued',raw if a==8.0 else ext,'C2','-'))
    for lab,r,c,ls in curves:
        ax[k].plot(Om,r,color=c,ls=ls,label=lab)
        ri=np.interp(x,Om,r); L1=(np.trapezoid if hasattr(np,"trapezoid") else np.trapz)(abs(ri-y),x)/(np.trapezoid if hasattr(np,"trapezoid") else np.trapz)(y,x)
        mm=Om>0.5; i=np.argmax(r*mm); rows.append((a,lab,Om[i],r[i],fwhm(Om,r),L1))
    j=np.argmax(y); rows.append((a,'DiagMC',x[j],y[j],fwhm(x,y),0.0))
    ax[k].set_xlim(0,x.max()); ax[k].set_ylim(0,1.25*max(y.max(),0.13)); ax[k].set_title(f'α={a}'); ax[k].set_xlabel('ω/ω₀')
ax[0].set_ylabel('Re σ(ω)'); ax[0].legend(frameon=False,fontsize=6)
fig.tight_layout(); fig.savefig('fig_optgauss_diagmc.pdf'); fig.savefig('fig_optgauss_diagmc.png',dpi=150)
for r in rows: print("alpha=%.2f %-30s peak=%.2f height=%.3f FWHM=%.2f L1=%.2f"%r)
