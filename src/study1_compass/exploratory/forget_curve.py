"""Exploratory: how fast the compass map is learned and lost."""
from main import *
ON=[1,2,4,8,16,32.5]; OFF=[0,1,2,4,8,16,32.5]
def one(seed):
    m=Model(seed,D0,False); n0,n1=ns(55),ns(32.5); v,z=heading(seed,D0); vv=v+av_noise(len(v)*DT,m.rng)
    W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]; g1=m.vis(z); g1[:ns(30)]=0; g1+=m.nz(len(z)); g2=m.cmp(z); g2[:n0]=0; g2+=m.nz(len(z))
    R,A,C=m.go(m.r0,W0[0],W0[1],vv[:n0],g1[:n0],g2[:n0],True,True); r=R[-1]
    def dark(r,A,C,ref,zl):
        e=[]
        for _ in range(4):
            v,dz,x=m.path(30); q=wrap(zl+dz-dz[0]); L=len(q); e.append(np.degrees(abs(wrap(popvec(m.go(r,A,C,x,m.nz(L),m.cmp(q)+m.nz(L))[0])-q-ref))).mean())
        return np.mean(e)
    on=[]; p=n0
    for t in ON:
        e=n0+ns(t); R,A,C=m.go(r,A,C,vv[p:e],g1[p:e],g2[p:e],True,True); r=R[-1]; k=min(K,len(R)); on.append(dark(r,A,C,circ_mean(wrap(popvec(R[-k:])-z[e-k:e])),z[e-1])); p=e
    ref=circ_mean(wrap(popvec(R[-K:])-z[-K:])); off=[]; q=0; zl=z[-1]
    for t in OFF:
        if t>q:
            v,dz,x=m.path(t-q); y=wrap(zl+dz-dz[0]); L=len(y); R,_,C=m.go(r,A,C,x,m.vis(y)+m.nz(L),m.nz(L),False,True); r=R[-1]; zl=y[-1]; q=t
        off.append(dark(r,A,C,ref,zl))
    return on,off
if __name__=="__main__":
    with Pool(4) as p: X=p.map(one,[4*10**6+i for i in range(100)],chunksize=5)
    a=np.array([x[0] for x in X]); b=np.array([x[1] for x in X]); np.savez('forget_curve.npz',on=a,off=b,ON=ON,OFF=OFF)
    s=lambda e:(87.23-e)/(87.23-8.98)
    print('paired s',ON,'S',s(a.mean(0)).round(2)); print('silent s',OFF,'S',s(b.mean(0)).round(2),'err',b.mean(0).round(1))
