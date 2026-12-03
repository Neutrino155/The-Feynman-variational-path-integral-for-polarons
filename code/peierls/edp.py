s=open('figAtlas.py').read()
i=s.index("if 'peierls' in which:")
blk=s[i:]
blk=blk.replace("fig,ax=plt.subplots(1,4,figsize=(7.8,2.7))","fig,ax0=plt.subplots(1,3,figsize=(7.4,2.7)); ax=[None]+list(ax0)")
j=blk.index("    gg=np.linspace(0,1,26)")
k=blk.index("    for j,aH in enumerate([0.0,0.5,1.5]):")
blk=blk[:k]+blk[j:]
blk=blk.replace("'(b) Peierls coupling'","'(a) Peierls coupling'").replace("'(c) bond-mode frequency'","'(b) bond-mode frequency'").replace("'(d) temperature'","'(c) temperature'")
open('figAtlas.py','w').write(s[:i]+blk)
