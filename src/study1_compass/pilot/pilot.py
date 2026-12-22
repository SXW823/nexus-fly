"""Stage 1 pilot: groups B, C and I only.
Rule: keep sigma=1 if a dark duration gives E_C >= 45 deg and E_I <= 15 deg, and take the shortest; otherwise lower sigma."""
import sys
from fast import *
from multiprocessing import Pool
DARK=[30,60,120]; SIG=[1.0,0.75,0.5]; REP=10
def nav(T,rng,s): return s*av_noise(T,rng)
def run(a):
    seed,sig=a; rng=np.random.default_rng(700000+seed); ra=make_network(); base=ER_BASE*ra.r_init.sum(); h=2*ra.determine_features_basic()[0]
    b=(np.cumsum([30,25,32.5])/DT).round().astype(int); n=b[-1]; T=n*DT; north=rng.uniform(-np.pi,np.pi)
    v,z=truth(T,rng); zy=truth(T,rng)[1]; vv=v+nav(T,rng,sig)
    N1,N2=noise(n,base,rng),noise(n,base,rng); W=[1.5*w/np.linalg.norm(w) for w in rng.uniform(0,1,(2,32,32))]
    g1=vm(ra,z,h); g1[:b[0]]=0; g1+=N1
    gc=vm(ra,wrap(zy+north),h); gc[:b[1]]=0; gc+=N2
    O=np.zeros_like(g1); Z=np.zeros((32,32)); k=int(5/DT)
    st={}
    R,A,_=sim2(ra.r_init,W[0],Z,vv,g1,O,True,False); d=wrap(popvec(R[-k:])-z[-k:]); ref=circ_mean(d)
    st['B']=(R[-1],A,Z,ref,abs(np.exp(1j*d).mean()))
    # ideal weights: fixed point of the learning rule, aligned to ref
    m=vm(ra,wrap(PHI-ref+north),h)+base/32
    st['I']=(R[-1],A,np.maximum(0,1-m)/17,ref,st['B'][4])
    R,A2,C2=sim2(ra.r_init,W[0],W[1],vv,g1,gc,True,True); d=wrap(popvec(R[-k:])-z[-k:])
    st['C']=(R[-1],A2,C2,circ_mean(d),abs(np.exp(1j*d).mean()))
    Tm=max(DARK); nn=int(Tm/DT); err={x:[] for x in('Bvis','Bdark','C','I','Cvis')}
    for _ in range(REP):
        v,dz=truth(Tm,rng); z0=wrap(z[-1]+dz-dz[0]); vv=v+nav(Tm,rng,sig); n1,n2=noise(nn,base,rng),noise(nn,base,rng)
        vis=vm(ra,z0,h)+n1; cmp_=vm(ra,wrap(z0+north),h)+n2; o=np.zeros_like(n2)
        for key,g,ga,gb in(('Bvis','B',vis,o),('Bdark','B',n1,o),('C','C',n1,cmp_),('I','I',n1,cmp_),('Cvis','C',vis,n2)):
            r0,Wa,Wb,rf,_=st[g]; r,_,_=sim2(r0,Wa,Wb,vv,ga,gb,False,False)
            e=np.degrees(abs(wrap(popvec(r)-z0-rf))); err[key].append([e[:int(t/DT)].mean() for t in DARK])
    return [np.mean(err[x],0) for x in('Bvis','Bdark','C','I','Cvis')]+[np.array([st[x][4] for x in'BCI'])]
if __name__=="__main__":
    out={}
    for s in SIG:
        with Pool(4) as p: X=p.map(run,[(i,s) for i in range(10)],chunksize=1)
        E=np.array([x[:5] for x in X]); Q=np.array([x[5] for x in X]); out[f's{s}']=E
        print(f'sigma {s}; columns dark/test {DARK} s; mean (SD over models)')
        for i,nm in enumerate(['B vision only','B dark','C dark','I dark','C vision only']): print(f'  {nm:14s}',[f'{m:.1f} ({q:.1f})' for m,q in zip(E[:,i].mean(0),E[:,i].std(0,ddof=1))])
        print('  offset stability in last 5 s of pairing (1=stable) B,C:',Q[:,0].round(2),Q[:,1].round(2),flush=True)
    np.savez('pilot.npz',**out)
