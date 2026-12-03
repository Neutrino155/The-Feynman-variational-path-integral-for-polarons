import re
pre=open('pre.tex').read(); body=open('body.tex').read(); fig1=open('fig0.tex').read()+'\n'+open('fig1.tex').read(); bib=open('bib_full.tex').read()
F={k:v for k,v in [x.split('@@\n',1) for x in open('figs.tex').read().split('@@@')[1:]]}
nums=open('nums.txt').read().split() if __import__('os').path.exists('nums.txt') else ['X','Y']
body=body.replace('MAXERR',nums[0]).replace('RENERR',nums[1])
body=body.replace('FIGBENCH',F['BENCH']).replace('FIGLAND',F['LAND']).replace('FIGRUB',F['RUB'])
# Fig 1 right after the opening paragraphs
body=body.replace('\\textit{Model and worldlines.}',fig1+'\n\n\\textit{Model and worldlines.}',1)
cited=set(k.strip() for c in re.findall(r'\\cite\{([^}]*)\}',body) for k in c.split(','))
items=re.findall(r'(\\bibitem\{([^}]*)\}.*?)(?=\\bibitem|\\end\{thebibliography\})',bib,flags=re.S)
keep=[t for t,k in items if k in cited]
missing=cited-set(k for t,k in items)
bib2='\\begin{thebibliography}{99}\\small\n'+''.join(keep)+'\\end{thebibliography}'
body=body.replace('BIB',bib2)
open('prl.tex','w').write(pre+body); print('missing refs:',missing,'| kept',len(keep))
