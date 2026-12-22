"""Does the learned offset wander? Learning on versus weights frozen after 120 s."""
from fast import *
from multiprocessing import Pool
def run(a):
    seed,h=a; rng=np.random.default_rng(seed+777); ra=make_network(); base=ER_BASE*ra.r_init.sum(); h0=ra.determine_features_basic()[0]
    T1,T2=120,330; n1,n2=int(T1/DT),int(T2/DT); v,z=truth(T1+T2,rng); vv=v+av_noise(T1+T2,rng)
    g=vm(ra,z,h*h0)+noise(n1+n2,base,rng); O=np.zeros_like(g); W=rng.uniform(0,1,(32,32)); W*=1.5/np.linalg.norm(W); Z=np.zeros((32,32))
    R,W1,_=sim2(ra.r_init,W,Z,vv[:n1],g[:n1],O[:n1],True,False)
    res=[]
    for L in(True,False):
        r,_,_=sim2(R[-1],W1,Z,vv[n1:],g[n1:],O[n1:],L,False)
        d=wrap(popvec(r)-z[n1:]); ref=circ_mean(d[:2000])
        w=int(5/DT); drift=[abs(np.degrees(wrap(circ_mean(d[int(t/DT)-w:int(t/DT)])-ref))) for t in(10,32.5,65,162.5,325)]
        res.append([tracking_error(popvec(r[:12000]),z[n1:n1+12000])]+drift)
    return res
if __name__=="__main__":
    for h in(1.0,2.0):
        with Pool(2) as p: X=np.array(p.map(run,[(s,h) for s in range(100)],chunksize=2))
        print('amp',h,'cols: 30s error | mean |offset change| after 10,32.5,65,162.5,325 s'); print(' learning on',X[:,0].mean(0).round(1)); print(' frozen     ',X[:,1].mean(0).round(1))
        print('  30s error CI on/frozen', [np.percentile(np.random.default_rng(0).choice(X[:,k,0],(5000,100)).mean(1),[2.5,97.5]).round(1).tolist() for k in(0,1)])
