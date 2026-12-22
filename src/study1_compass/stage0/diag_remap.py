"""Item 2 from one saved state: each cue alone, learning on versus frozen."""
from fast import *
from multiprocessing import Pool
def run(a):
    seed,delta=a; rng=np.random.default_rng(seed+333); ra=make_network(); base=ER_BASE*ra.r_init.sum(); h=2*ra.determine_features_basic()[0]
    b=(np.cumsum([30,25,25,32.5,12.5])/DT).round().astype(int); n=b[-1]; T=n*DT; delta=delta*(1 if seed%2 else -1)
    v,z=truth(T,rng); z2=z.copy(); z2[b[2]:]+=delta; vv=v+av_noise(T,rng)
    s1,s2=vm(ra,z,h),vm(ra,z2,h); N1,N2=noise(n,base,rng),noise(n,base,rng)
    g1,g2=s1.copy(),s2.copy(); g1[:b[0]]=0; g2[:b[1]]=0; g1[b[1]:b[2]]=0
    W=[1.5*w/np.linalg.norm(w) for w in rng.uniform(0,1,(2,32,32))]
    R,A,B=sim2(ra.r_init,W[0],W[1],vv[:b[3]],(g1+N1)[:b[3]],(g2+N2)[:b[3]],True,True)
    p=popvec(R); k=2000; off=lambda pp,zz: circ_mean(wrap(pp-zz))
    both=[off(p[-k:],q[b[3]-k:b[3]]) for q in(z,z2)]
    ini=[off(p[b[1]-k:b[1]],z[b[1]-k:b[1]]),off(p[b[2]-k:b[2]],z2[b[2]-k:b[2]])]
    out=[abs(wrap(both[i]-ini[i])) for i in(0,1)]
    e=slice(b[3],n)
    for L in(True,False):
        for i,(s,q) in enumerate(((s1,z),(s2,z2))):
            ga=N1[e]+(s[e] if i==0 else 0); gb=N2[e]+(s[e] if i==1 else 0)
            r,_,_=sim2(R[-1],A,B,vv[e],ga,gb,L,L); out.append(abs(wrap(off(popvec(r[-k:]),q[n-k:n])-both[i])))
    return np.degrees(out)
if __name__=="__main__":
    bt=lambda q:np.percentile(np.random.default_rng(0).choice(q,(10000,len(q))).mean(1),[2.5,97.5]).round(1).tolist()
    for d in(0,120):
        with Pool(2) as p: X=np.array(p.map(run,[(s,np.radians(d)) for s in range(100)],chunksize=5))
        print('delta',d)
        for i,n in enumerate(['|both-initial| cue1','|both-initial| cue2','solo-both cue1 learning on','cue2 learning on','cue1 frozen','cue2 frozen']): print('  ',n,X[:,i].mean().round(1),bt(X[:,i]))
        print('   cue1 minus cue2 change',(X[:,0]-X[:,1]).mean().round(1),bt(X[:,0]-X[:,1]))
