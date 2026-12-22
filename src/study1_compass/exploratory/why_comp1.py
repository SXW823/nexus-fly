"""Exploratory: why learning is far below the best weights with one strong connection. 12 models, 6 test trajectories."""
from stage2 import *
import stage2
def g_(a):
    i,con=a; seed,other=8*10**6+i,8*10**6+(i+1)%100; P=D0; m,z,B,st=setup(seed,other,P,[con],'AI'); A,I=st[nm(con),'A'],st[nm(con),'I']; id,sc=I[5:]; cap=1/P['gd']; nn=ns(30); D=[]; cs,sn=np.cos(PHI),np.sin(PHI)
    for _ in range(4): v_,dz,x=m.path(30); q=wrap(z[-1]+dz-dz[0]); D.append((m.nz(nn)@B[1].T,m.cmp(q)+m.nz(nn),x,q+B[2]))
    rng=np.random.default_rng([seed,77]); best=(9,None)
    for s in range(6): # shorter search than in stage2.py
        c=rng.uniform(0,cap,id.shape); M=V=0*c
        for k in range(1,221):
            o=[grad(B[0],id,c,sc,*d,cs,sn) for d in D]; f=np.mean([y[0] for y in o]); G=np.mean([y[1] for y in o],0)
            if f<best[0]: best=(f,c.copy())
            G=G/max(1.,np.linalg.norm(G)); M=.9*M+.1*G; V=.99*V+.01*G*G; c=(c-cap*.05/(1+k/150)*(M/(1-.9**k))/(np.sqrt(V/(1-.99**k))+1e-10)).clip(0,cap)
    c=best[1]; W={'best':(c,B),'learned':(A[2],None),'ideal':(I[2],B)}
    for a_ in(.03,.06,.12,.25,.5): W[f'learned x{a_}']=(A[2]*a_,None)
    for a_ in(.06,.12,.25,.5): W[f'ideal x{a_}']=(I[2]*a_,B)
    W['best pattern x mean only']=(np.full_like(c,c.mean()),B); W['best on/off (on=cap)']=(np.where(c>cap/2,cap,0.),B)
    keep=c>cap*.05; W['ideal, only where best is on']=(np.where(keep,I[2],0),B); W['learned, only where best is on']=(np.where(keep,A[2],0),None)
    E={k:[] for k in W}
    for _ in range(6):
        v_,dz,x=m.path(30); q=wrap(z[-1]+dz-dz[0]); n1,Q=m.nz(nn),m.cmp(q)+m.nz(nn)
        for k,(w,b) in W.items(): s=(B[0],B[1]) if b else (A[0],A[1]); E[k].append(err(sim4(*s,id,w,sc,x,n1,Q,False,False,0.,1.)[0],q,B[2] if b else A[3]))
    pre=wrap(PHI[id[:,0]]-m.north+B[2]-PHI) if con[0]==1 else np.zeros(32)
    return {k:float(np.mean(x)) for k,x in E.items()},(c/cap).ravel().tolist(),(A[2]/cap).ravel().tolist(),(I[2]/cap).ravel().tolist(),wrap(pre+np.pi).tolist()
if __name__=="__main__":
    with Pool(4) as p: R=p.map(g_,[(i,(1,'comp')) for i in range(12)],chunksize=1)
    json.dump(R,open('why_comp1.json','w'))
    for k in R[0][0]: print(f'{k:32s}',np.mean([r[0][k] for r in R]).round(1),np.round([r[0][k] for r in R],0))
    b,a,i,d=[np.concatenate([r[j] for r in R]) for j in(1,2,3,4)]; print('best: share <5% cap',(b<.05).mean().round(2),'share >50%',(b>.5).mean().round(2),'mean best/learned/ideal',b.mean().round(2),a.mean().round(2),i.mean().round(2))
    e=np.degrees(abs(d))
    for lo in range(0,180,30): s=(e>=lo)&(e<lo+30); print('bump-to-EPG angle when the input fires',lo,'n',s.sum(),'mean weight best/learned/ideal',b[s].mean().round(2),a[s].mean().round(2),i[s].mean().round(2),'share on',(b[s]>.05).mean().round(2))
