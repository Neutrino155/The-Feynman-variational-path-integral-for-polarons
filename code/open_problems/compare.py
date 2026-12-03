import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=np.load('dmc_defilippis2006.npz')
def fwhm(x,y):
    i=np.argmax(y); h=y[i]/2
    l=i
    while l>0 and y[l]>h: l-=1
    r=i
    while r<len(y)-1 and y[r]>h: r+=1
    return x[r]-x[l]
alphas=[1.0,5.25,6.5,8.0]
fig,ax=plt.subplots(1,4,figsize=(12,3))
rows=[]
for k,a in enumerate(alphas):
    S=json.load(open(f'spec_{a}.json')); Om=np.array(S['Om']); d=D[str(a)]
    m=(d[:,0]>0.5); x,y=d[m,0],d[m,1]
    ax[k].plot(x,y,'o',mfc='none',ms=3,color='k',label='DiagMC')
    for key,c,lab in [('fhip','C0','FHIP/DSG'),('sc','C3','self-consistent')]:
        if key not in S: continue
        r=np.array(S[key]); ax[k].plot(Om,r,color=c,label=lab)
        ri=np.interp(x,Om,r); L1=(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(abs(ri-y),x)/(np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(y,x)
        i=np.argmax(r); rows.append((a,key,Om[i],r[i],fwhm(Om,r),L1))
    j=np.argmax(y); rows.append((a,'DiagMC',x[j],y[j],fwhm(x,y),0.0))
    ax[k].set_xlim(0,x.max()); ax[k].set_ylim(0,1.25*max(y.max(),0.13)); ax[k].set_title(f'α={a}'); ax[k].set_xlabel('ω/ω₀')
ax[0].set_ylabel('Re σ(ω)'); ax[0].legend(frameon=False,fontsize=7)
fig.tight_layout(); fig.savefig('fig_diagmc_comparison.pdf'); fig.savefig('fig_diagmc_comparison.png',dpi=150)
for r in rows: print("alpha=%.2f %-8s peak=%.2f height=%.3f FWHM=%.2f L1=%.2f"%r)
