import numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
import memB, dressed
AH=[0.25,0.5,0.75,1.0,1.5,2.0,3.0]; TT=[0.25,0.35,0.5,0.7,1.0,1.4,2.0,3.0]; out={}
for a in AH:
    warm=None
    for T in TT:
        m=memB.solve(a,1/T,warm=warm,quick=warm is not None); warm=m['rates']
        rs=dressed.solve(a,T,chi_target=m['chi0'])                       # static Gibbs-Bogoliubov dressing
        rr=dressed.solve(a,T,chi_target=m['chi0'],f_fixed=m['f_ret'])    # retarded dressing from the memory walk
        out[(a,T)]=dict(f_ret=m['f_ret'],f_gb=rs['f'],g=rs['g'],mu_gb=rs['mu'],mu_ret=rr['mu'],coh_ret=rr['mu_coh'],inc_ret=rr['mu_inc'],chi0=m['chi0'],F=m['F'])
        print(a,T,'f/g GB',round(rs['f']/rs['g'],3),'ret',round(m['f_ret']/rs['g'],3),'mu GB',round(rs['mu'],4),'ret',round(rr['mu'],4),flush=True)
        pickle.dump(out,open('retgrid.pkl','wb'))
