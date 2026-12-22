"""Item 4: cue-shift protocol of the authors' Fig. 4, using the compiled port."""
import sys
from fast import *
from multiprocessing import Pool
AM=np.arange(0.5,1.05,0.05)
def acc(p,z,e):                       # mean of 1 - circular variance, 8 s window
    c=np.r_[0,np.cumsum(np.exp(1j*(p-z)))]; i=np.arange(e-5000,e); return np.mean(abs(c[i+1]-c[i-3199])/3200)
def run(seed):
    rng=np.random.default_rng(seed); ra=make_network(); base=ER_BASE*ra.r_init.sum(); h0=ra.determine_features_basic()[0]
    first_fixed=seed%2==0; T=342.5; n=int(T/DT); s=int(12.5/DT); on=int(80/DT); out=[]
    for a in AM:
        v,z=truth(T,rng); z1,z2=z.copy(),z.copy(); nsh=20
        for j in range(1,nsh+1):
            (z1 if j%2 else z2)[on+j*s:]+=np.radians(120)*rng.choice([-1,1])
        a1,a2=(0.75,a) if first_fixed else (a,0.75)
        g1,g2=vm(ra,z1,a1*h0),vm(ra,z2,a2*h0); i30,i55=int(30/DT),int(55/DT)
        g1[:i30]=0; g2[:i55]=0; g1[i55:on]=0
        W0=init_W_rng(rng)
        R,_,_=sim2(ra.r_init,W0,W0,v+av_noise(T,rng),g1+noise(n,base,rng),g2+noise(n,base,rng),True,True)
        p=PHI[R.argmax(1)]; k=2000; pref=[]
        od=lambda zz,t: abs(np.mean(abs(wrap(p[t:t+k]-zz[t:t+k])))-np.mean(abs(wrap(p[t-k:t]-zz[t-k:t]))))
        for j in range(1,nsh+1):
            t=on+j*s; d1,d2=od(z1,t),od(z2,t); dv,df=(d2,d1) if first_fixed else (d1,d2)
            pref.append((df-dv)/(df+dv))  # +1: bump follows varied cue
        A1,A2=acc(p,z,i55),acc(p,z,on); av,af=(A2,A1) if first_fixed else (A1,A2)
        out.append([av/af,np.mean(pref),av,af])
    return out
def init_W_rng(rng):
    W=rng.uniform(0,1,(32,32)); return 1.5*W/np.linalg.norm(W)
if __name__=="__main__":
    with Pool(2) as p: X=np.array(p.map(run,range(int(sys.argv[1])),chunksize=1))
    np.savez('cue_shift.npz',X=X,amps=AM)
    import scipy.stats as st
    print(st.linregress(X[...,0].ravel(),X[...,1].ravel()))
    print('pref by amplitude',X[...,1].mean(0).round(2)); print('accuracy by amplitude',X[...,2].mean(0).round(2))
    sl=np.array([np.polyfit(AM,x[:,1],1)[0] for x in X]); sr=np.array([np.polyfit(x[:,0],x[:,1],1)[0] for x in X])
    rng=np.random.default_rng(0)
    for nme,q in(('vs amplitude',sl),('vs accuracy ratio',sr)):
        b=rng.choice(q,(10000,len(q))).mean(1); print('slope',nme,q.mean().round(2),np.percentile(b,[2.5,97.5]).round(2))
