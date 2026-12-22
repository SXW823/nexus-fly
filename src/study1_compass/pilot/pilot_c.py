"""Why the error of group C varies: following gain, and match of drive and autocorrelation."""
from fast import *
from multiprocessing import Pool
def run(seed):
    rng=np.random.default_rng(700000+seed); ra=make_network(); base=ER_BASE*ra.r_init.sum(); h=2*ra.determine_features_basic()[0]
    b=(np.cumsum([30,25,32.5])/DT).round().astype(int); n=b[-1]; T=n*DT; north=rng.uniform(-np.pi,np.pi); k=2000
    v,z=truth(T,rng); zy=truth(T,rng)[1]; vv=v+av_noise(T,rng)
    N1,N2=noise(n,base,rng),noise(n,base,rng); W=[1.5*w/np.linalg.norm(w) for w in rng.uniform(0,1,(2,32,32))]
    g1=vm(ra,z,h); g1[:b[0]]=0; g1+=N1; gc=vm(ra,wrap(zy+north),h); gc[:b[1]]=0; gc+=N2
    R,A,C=sim2(ra.r_init,W[0],W[1],vv,g1,gc,True,True); p=popvec(R[b[1]:]); s=slice(b[1],n)
    lockv=abs(np.exp(1j*(p-z[s]))[-k:].mean()); lockc=abs(np.exp(1j*(p-zy[s]))[-k:].mean()); ref=circ_mean(wrap(p[-k:]-z[-k:]))
    Tm=30; nn=int(Tm/DT); res=[]; off=[]; gains=[]
    for i in range(6):
        v,dz=truth(Tm,rng); z0=wrap(z[-1]+dz-dz[0]); vv=v+av_noise(Tm,rng); rot=np.radians([-90,-60,-30,30,60,90][i])
        zz=z0.copy(); zz[nn//2:]+=rot
        r,_,_=sim2(R[-1],A,C,vv,noise(nn,base,rng),vm(ra,wrap(zz+north),h)+noise(nn,base,rng),False,False); d=wrap(popvec(r)-z0)
        a,b_=circ_mean(d[nn//2-k:nn//2]),circ_mean(d[-k:]); gains.append((rot,wrap(b_-a))); off.append(a)
        res.append(np.degrees(abs(wrap(d[:nn//2]-circ_mean(d[:nn//2]))).mean()))
    G=np.array(gains); return [lockv,lockc,np.mean(res),np.degrees(abs(wrap(circ_mean(off)-ref))),(G[:,0]*G[:,1]).sum()/(G[:,0]**2).sum()]
def act(s):
    rng=np.random.default_rng(s); z=truth(32.5,rng)[1]; c=np.exp(1j*z); f=np.fft.fft(c,2*len(c)); return (np.fft.ifft(abs(f)**2)[:4000].real/np.arange(len(c),len(c)-4000,-1))
if __name__=="__main__":
    with Pool(4) as p: X=np.array(p.map(run,range(10)))
    print('C per model: lock to vision, lock to (mismatched) compass in pairing | dark error after removing offset | |dark offset - ref| | follow gain'); print(X.round(2)); print('mean',X.mean(0).round(2))
    ra=make_network(); h=2*ra.determine_features_basic()[0]
    print('mean compass drive, relative difference between two trajectories', [round(float(abs(vm(ra,truth(32.5,np.random.default_rng(i))[1],h).mean()/vm(ra,truth(32.5,np.random.default_rng(i+50))[1],h).mean()-1)),5) for i in range(3)])
    for n in(10,100):
        t=[]
        for o in(0,5000):
            a=np.mean([act(o+i) for i in range(n)],0); t.append(np.argmax(a<np.exp(-1))*DT if (a<np.exp(-1)).any() else np.nan)
        print('n',n,'autocorrelation time (s) real/mismatched',np.round(t,3))
