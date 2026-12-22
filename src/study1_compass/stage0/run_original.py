"""Items 1, 2, 3 and 5 with the authors' unmodified simulator."""
import sys, time
from common import *
from multiprocessing import Pool
AMPS = [0, 0.5, 1.0, 2.0]

def exp_fig2(seed):
    """Authors' Fig. 2 protocol: one cue, 120 s training + 30 s test."""
    ra = make_network(); base = ER_BASE*np.sum(ra.r_init); np.random.seed(seed)
    T=150; n0=int(120/DT)
    v,z = rn.generate_ground_truth(DT,T); nv = rn.generate_AV_input_noise(DT,T); W0=init_W(); out=[]
    for a in AMPS:
        np.random.seed(seed+10**6)
        g,_,_ = rn.generate_ER_input(ra,T,v,z,h_scale=a)
        g = g+er_noise(g,base); ra.W=W0.copy()
        ra.simulate(T,v=v+nv,g=g,learn=True,trace=True)
        r=ra.r_trace[n0:]; feats=np.array([ra.determine_features_basic(ydata=x) for x in r[::20]])
        out.append([tracking_error(popvec(r),z[n0:]), tracking_error(ra.determine_bumpPosition(ydata=r),z[n0:]),
                    feats[:,0].mean(), np.degrees(feats[:,1].mean())])
    return out

def exp_fig5(args):
    """Authors' Fig. 5 protocol (delta=0). delta != 0: cue 2 is rotated by delta from pairing onwards."""
    seed, delta = args
    ra = make_network(); base = ER_BASE*np.sum(ra.r_init); np.random.seed(seed)
    b = np.cumsum([30,25,25,32.5,12.5,12.5]); T=b[-1]; i=(b/DT).round().astype(int)
    v,z = rn.generate_ground_truth(DT,T)
    z2=z.copy(); z2[i[2]:]+=delta
    g1,_,_=rn.generate_ER_input(ra,T,v,z); g2,_,_=rn.generate_ER_input(ra,T,v,z2)
    g1[:i[0]]=0; g2[:i[1]]=0; g1[i[1]:i[2]]=0; g2[i[3]:i[4]]=0; g1[i[4]:]=0
    nv=rn.generate_AV_input_noise(DT,T)
    g1=g1+er_noise(g1,base); g2=g2+er_noise(g2,base)
    ra.W=init_W(); ra.W2=init_W()
    ra.simulate_two_cues(T,v=v+nv,g=g1,g2=g2,learn=True,trace=True)
    p=popvec(ra.r_trace); k=int(5/DT)          # last 5 s of each block
    off=lambda zz,e: circ_mean(wrap(p[e-k:e]-zz[e-k:e]))
    # offsets of cue1: solo, both, final solo; same for cue2
    c1=[off(z,i[1]),off(z,i[3]),off(z,i[4])]; c2=[off(z2,i[2]),off(z2,i[3]),off(z2,i[5])]
    return c1+c2

if __name__=="__main__":
    n=int(sys.argv[1]); t=time.time()
    seeds=np.arange(n)+1000
    with Pool(int(sys.argv[3]), maxtasksperchild=4) as p:
        A=np.array(p.map(exp_fig2,seeds,chunksize=1)); print('fig2',time.time()-t,flush=True)
        B=np.array(p.map(exp_fig5,[(s+5000,0.0) for s in seeds],chunksize=1)); print('fig5',time.time()-t,flush=True)
        sg=np.where(np.arange(n)%2,1,-1)
        C=np.array(p.map(exp_fig5,[(s+9000,q*np.radians(120)) for s,q in zip(seeds,sg)],chunksize=1)); print('conf',time.time()-t,flush=True)
    np.savez(sys.argv[2],amps=AMPS,fig2=A,fig5=B,conflict=C,sign=sg)
