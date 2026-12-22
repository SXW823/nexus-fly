"""Exploratory: share of silent rings at the end of pairing, one versus two channels."""
import json
from main import *
R=json.load(open('robust.json')); S0=make_network().r_init.sum()
def f(j):
    P=R[j]['P']; o=[]
    for s in range(12):
        seed=3*10**6+1000*j+s; m=Model(seed,P,False); v,z=heading(seed,P); n=len(v); vv=v+P['sig']*av_noise(n*DT,m.rng)
        W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]; g=m.vis(z); g[:ns(30)]=0; h=m.cmp(z); h[:ns(55)]=0; g+=m.nz(n); h+=m.nz(n)
        o.append([m.go(m.r0,W0[0],W0[1]*c,vv,g,h*c,True,c>0)[0][-1].sum()<1e-6 for c in(0,1)])
    return np.mean(o,0)
if __name__=="__main__":
    with Pool(4) as p: D=np.array(p.map(f,range(len(R))))
    np.savez('robust_cause.npz',D=D); v=np.array([r['v']['H1'] for r in R])
    for k in('yes','unclear','no'): print(k,(v==k).sum(),'silent fraction with vision only',D[v==k,0].mean().round(2),'with both channels: mean',D[v==k,1].mean().round(2),'min',D[v==k,1].min().round(2),'max',D[v==k,1].max().round(2))
    P=np.array([[r['P'][k] for k in D0] for r in R]); y=D[:,1]
    print({k:round(float(np.corrcoef(P[:,i],y)[0,1]),2) for i,k in enumerate(D0)})
