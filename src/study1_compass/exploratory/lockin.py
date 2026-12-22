"""Exploratory: does silencing by strong compass synapses lock in wrong weights? Varies initial weights and pairing time."""
from stage2 import *
CASE=[((1,'comp'),i,t) for i in(1.,.3,.1,0.) for t in(1,4)]+[((2,'comp'),i,1) for i in(1.,0.)]+[((4,'comp'),i,1) for i in(1.,0.)]+[((32,'raw'),i,1) for i in(1.,0.)]
def f(i):
    seed=8*10**6+i; P=D0; m=Model(seed,P,False); Z=np.zeros((32,32)); L=ns(55); nn=ns(30); v,z=truth(55+4*PAIR,np.random.default_rng([seed,3]),P['turn']); n=len(v)
    vv=v+P['sig']*av_noise(n*DT,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]; g1=m.vis(z); g1[:ns(30)]=0; g1+=m.nz(n); g2=m.cmp(z)+m.nz(n)
    R,A0,_=m.go(m.r0,W0[0],Z,vv[:L],g1[:L],0*g1[:L],True,False); r1=R[-1]; o=[]; S=[]
    for (k,ver),a,t in CASE:
        id=ids(seed)[:,:k].copy(); sc=32/k if ver=='comp' else 1.; pa=slice(L,L+ns(PAIR*t)); R,A,c=sim4(r1,A0,id,a*np.take_along_axis(W0[1],id,1),sc,vv[pa],g1[pa],g2[pa],True,True,P['eta'],P['gd'])
        rf=circ_mean(wrap(popvec(R[-K:])-z[pa][-K:])); e=np.degrees(abs(wrap(PHI[id[:,0]]-m.north+np.pi+rf-PHI))) ; S.append((R[-1],A,id,c,sc,rf,z[pa][-1])); w=c[:,0]*P['gd']; o.append([0,w[e<30].mean() if (e<30).any() else np.nan,w[e>90].mean(),err(R[-ns(20):],z[pa][-ns(20):],rf)])
    for _ in range(6):
        v_,dz,x=m.path(30); n1,n2=m.nz(nn),m.nz(nn)
        for j,(r,A,id,c,sc,rf,z0) in enumerate(S): q=wrap(z0+dz-dz[0]); o[j][0]+=err(sim4(r,A,id,c,sc,x,n1,m.cmp(q)+n2,False,False,0.,1.)[0],q,rf)/6
    return o
if __name__=="__main__":
    with Pool(4) as p: R=np.array(p.map(f,range(40),chunksize=1))
    np.savez('lockin.npz',R=R); rng=np.random.default_rng(1); ix=rng.integers(0,40,(5000,40))
    for j,c in enumerate(CASE): e=R[:,j,0]; print(c,'dark error %.1f'%e.mean(),np.percentile(e[ix].mean(1),[2.5,97.5]).round(1),'weight/cap where bump and input coincide %.2f, opposite %.2f; error in last 20 s of pairing %.1f'%tuple(np.nanmean(R[:,j,1:],0)))
