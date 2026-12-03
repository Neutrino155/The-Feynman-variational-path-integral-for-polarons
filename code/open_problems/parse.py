import re,sys,numpy as np
def tokens(f): return open(f).read().replace('\n',' ').split()
def markers(f):
    t=tokens(f); out=[]
    for i in range(len(t)-2):
        if t[i]=='{' and t[i+1]=='m24}' and t[i+2]=='R':
            n=int(t[i-1]); nums=list(map(float,t[i-1-2*n:i-1]))
            out.append(np.array(nums).reshape(n,2))
    return out
def frames(f):
    s=open(f).read().replace('\n',' ')
    return [tuple(map(int,m)) for m in re.findall(r'(\d+) (\d+) (\d+) (\d+) bl',s)]
def yticks(f,x0):
    s=open(f).read().replace('\n',' ')
    return sorted(set(int(y) for y in re.findall(r'%d (\d+) m -34 X'%(x0+34),s)))
def xticks(f,y0):
    s=open(f).read().replace('\n',' ')
    return sorted(set(int(x) for x in re.findall(r'(\d+) %d m -34 Y'%(y0+34),s)))
if __name__=="__main__":
    f=sys.argv[1]
    for fr in frames(f): print('frame',fr,'yt',yticks(f,fr[2])[:6],'xt',xticks(f,fr[3]))
    for m in markers(f): print(len(m), m[0], m[-1])
