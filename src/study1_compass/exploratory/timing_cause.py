"""Exploratory: same parameter sets, compass connected at 0 s or at 55 s."""
import json
from balance import *
def f(a):
    P,seed=a; m=Model(seed,P,False); v,z=heading(seed,P); n=len(v); vv=v+P['sig']*av_noise(n*DT,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]
    g=m.vis(z); g[:ns(30)]=0; h=m.cmp(z); h[:ns(55)]=0; g+=m.nz(n); h+=m.nz(n); c=ns(55); Z=np.zeros((32,32)); s=lambda R:R[-1].sum()<1e-6
    R,A,C=m.go(m.r0,W0[0],W0[1],vv[:c],g[:c],h[:c],True,True); a0=s(R); a1=s(m.go(R[-1],A,C,vv[c:],g[c:],h[c:],True,True)[0])
    R,A,C=m.go(m.r0,W0[0],Z,vv[:c],g[:c],0*h[:c],True,False); b0=s(R); b1=s(m.go(R[-1],A,W0[1],vv[c:],g[c:],h[c:],True,True)[0]); return a0,a1,b0,b1
if __name__=="__main__":
    with Pool(4) as p:
        for name,fn,b in(('stage 1 sets','robust.json',3*10**6),('balance sets','balance_robust.json',6*10**6)):
            R=json.load(open(fn)); D=np.array(p.map(f,[(r['P'],b+1000*j+s) for j,r in enumerate(R) for s in range(12)],chunksize=8),float).reshape(len(R),12,4).mean(1)
            print(name,'silent fraction: from start (at 55 s, at end), mid-way (at 55 s, at end)',D.mean(0).round(3),'sets with any silence',(D>0).sum(0))
        R=json.load(open('robust.json')); c=0; o=[]
        for j,r in enumerate(R):
            X=batch3(p,np.arange(20)+3*10**6+1000*j,r['P'],4,False,VAR[:1]); h1,h3,V,pt=judge(X,'P0',2000); o.append((h1,h3))
        ok=np.array([a=='yes'==b for a,b in o]); was=np.array([r['v']['H1']=='yes'==r['v']['H3'] for r in R]); print('stage 1 sets: passed then',was.sum(),'pass with mid-way connection',ok.sum(),'only now',(ok&~was).sum(),'only then',(was&~ok).sum())
