"""Gate test: oracle versus random wiring at the same number of connections and synapse cap. Criteria: provenance/preregistered_criteria.md
python wiring.py select 12 | test 100 | best 20 | smoke
rand: random. oracle: inputs delta away from the EPG. rot: the oracle pattern rotated by a random angle."""
import stage2
from stage2 import *
from collections import defaultdict
DEL=[60,75,90,105,120,150,180]; KW=[1,2,4,8]
def wire(m,ref,k,delta,rot=0.):
    """k/2 neighbouring inputs around +delta and k/2 around -delta (k=1: alternating side)."""
    A=[]
    for n in range(32):
        if k==1: a=[delta*(1 if n%2 else -1)]
        else: h=(np.arange(k//2)-(k//2-1)/2)*11.25; a=np.r_[delta+h,-delta-h] if delta<180 else 180+(np.arange(k)-(k-1)/2)*11.25
        p=PHI[n]+np.radians(a)+m.north+np.pi-ref+rot; i=np.round((wrap(p)+np.pi)/(2*np.pi/32)).astype(int)%32
        i=list(dict.fromkeys(i.tolist())); j=1
        while len(i)<k: # rounding collisions: take the next free neighbour
            q=(i[-1]+j)%32; j+=1
            if q not in i: i.append(q)
        A.append(i)
    return np.array(A)
def prep(seed,other,P):
    m,z,B,st=setup(seed,other,P,[(32,'raw')],'CI'); return m,z,B,st
def learn(seed,other,P,m0,B,wir):
    """Replays the exact Stage 2 pairing of this model with given wirings (same initial network, path and noise)."""
    m=Model(seed,P,False); Z=np.zeros((32,32)); b=np.cumsum([ns(30),ns(25),ns(PAIR)]); n=b[-1]; v,z=heading(seed,P)
    vv=v+P['sig']*av_noise(n*DT,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]; g1=m.vis(z); g1[:b[0]]=0; g1+=m.nz(n); N2=m.nz(n); pa=slice(b[1],n)
    R,A0,_=m.go(m.r0,W0[0],Z,vv[:b[1]],g1[:b[1]],0*g1[:b[1]],True,False); r1=R[-1]; o={}
    for key,id in wir.items():
        R,A,c=sim4(r1,A0,id,np.take_along_axis(W0[1],id,1),1.,vv[pa],g1[pa],m.cmp(z)[pa]+N2[pa],True,True,P['eta'],P['gd']); o[key]=(R[-1],A,c,circ_mean(wrap(popvec(R[-K:])-z[-K:])),float(R[-1].sum()<1e-6),id,1.)
    return o
def tests(m,P,z,B,S,rep,vis=True):
    out=defaultdict(list); nn=ns(30)
    for _ in range(rep):
        v_,dz,x=m.path(30); q=wrap(z[-1]+dz-dz[0]); n1,n2=m.nz(nn),m.nz(nn); V,Q=m.vis(q)+n1,m.cmp(q)+n2
        out['vis_B'].append(err(m.go(B[0],B[1],np.zeros((32,32)),x,V,n2*0)[0],q,B[2]))
        for k,s in S.items():
            out['dark_'+k].append(err(run2(m,P,s,x,n1,Q)[0],q,s[3]))
            if vis and k[0] in'or': out['vis_'+k].append(err(run2(m,P,s,x,V,n2)[0],q,s[3]))
    return {k:float(np.mean(x)) for k,x in out.items()}
def sel(a):
    seed,other,P=a; m,z,B,_=prep(seed,other,P); w={f'o{k}_{d}':wire(m,B[2],k,d) for k in KW for d in DEL}; return tests(m,P,z,B,learn(seed,other,P,m,B,w),6,False)
def tst(a):
    seed,other,P,D,rep=a; m,z,B,st=prep(seed,other,P); full=ids(seed); rot=np.random.default_rng([seed,10]).uniform(-np.pi,np.pi); w={'raw32':full}
    for k in KW: w[f'rand{k}']=full[:,:k].copy(); w[f'oracle{k}']=wire(m,B[2],k,D[k]); w[f'Rot{k}']=wire(m,B[2],k,D[k],rot)
    S=learn(seed,other,P,m,B,w); S['C']=st['raw32','C']; S['I']=st['raw32','I']; return tests(m,P,z,B,S,rep)
def bst(a):
    """Best weights for a given wiring: the Stage 2 optimiser with its wiring replaced by the oracle's."""
    seed,other,P,k,d=a; m,z,B,_=prep(seed,other,P); id=wire(m,B[2],k,d); old=stage2.ids; stage2.ids=lambda s:id
    try: return stage2.optimise((seed,other,P,(k,'raw')))
    finally: stage2.ids=old
if __name__=="__main__":
    mode=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 0; J=lambda b,n:[(b+i,b+(i+1)%n,D0) for i in range(n)]
    with Pool(4) as pool:
        if mode=='smoke':
            m,z,B,_=prep(5,6,D0); st=setup(5,6,D0,[(4,'raw')],'A')[3]['raw4','A']; s=learn(5,6,D0,m,B,{'x':ids(5)[:,:4].copy()})['x']; print('replay equals Stage 2',abs(s[2]-st[2]).max(),s[3]-st[3])
            for k in KW:
                for d in(60,180): w=wire(m,B[2],k,d); a=np.degrees(wrap(PHI[w]-m.north-np.pi+B[2]-PHI[:,None])); print(k,d,'distinct',all(len(set(x))==k for x in w.tolist()),'angles',np.sort(a[1]).round(0),'uses per ER',np.bincount(w.ravel(),minlength=32).min(),np.bincount(w.ravel(),minlength=32).max())
        elif mode=='select':
            R=pool.map(sel,J(10*10**6,N),chunksize=1); D={}
            for k in KW: e={d:np.mean([r[f'dark_o{k}_{d}'] for r in R]) for d in DEL}; D[k]=min(e,key=e.get); print(k,{d:round(x,1) for d,x in e.items()},'chosen',D[k])
            json.dump(D,open('wiring_delta.json','w'))
        elif mode=='test':
            D={int(k):d for k,d in json.load(open('wiring_delta.json')).items()}; R=pool.map(tst,[(*x,D,10) for x in J(11*10**6,N)],chunksize=1); X={k:np.array([r[k] for r in R]) for k in R[0]}; np.savez('wiring_test.npz',**X)
            rng=np.random.default_rng(4); ix=rng.integers(0,N,(10000,N)); b=lambda k:X[k][ix].mean(1); den=X['dark_C'].mean()-X['dark_I'].mean(); bd=b('dark_C')-b('dark_I'); ci=lambda q:np.percentile(q,[2.5,97.5]).round(2).tolist(); G=[]
            for k in KW:
                for g in('rand','Rot','oracle'): n=f'{g}{k}'; print(n,'dark %.1f'%X['dark_'+n].mean(),'S %.2f'%((X['dark_C'].mean()-X['dark_'+n].mean())/den),ci((b('dark_C')-b('dark_'+n))/bd),*(['vis %.1f'%X['vis_'+n].mean(),'vs B',ci(b('vis_'+n)-b('vis_B'))] if 'vis_'+n in X else []))
                q=[(X[f'dark_{g}{k}'].mean()-X[f'dark_oracle{k}'].mean())/den for g in('rand','Rot')]; c=[ci((b(f'dark_{g}{k}')-b(f'dark_oracle{k}'))/bd) for g in('rand','Rot')]; print('   oracle-rand %.2f'%q[0],c[0],'oracle-rot %.2f'%q[1],c[1])
                if k<=4: G.append((c[0],c[1]))
            print('full',X['dark_raw32'].mean().round(1),'C',X['dark_C'].mean().round(1),'I',X['dark_I'].mean().round(1),'GATE','worth' if any(a[0]>.1 and c[0]>0 for a,c in G) else 'not worth' if all(a[1]<.1 for a,c in G) else 'unclear')
        else:
            D={int(k):d for k,d in json.load(open('wiring_delta.json')).items()}; X=np.load('wiring_test.npz'); C,I=X['dark_C'].mean(),X['dark_I'].mean(); J2=[(11*10**6+i,11*10**6+(i+1)%100,D0) for i in range(N)]; res={}
            for k in(1,2,4):
                r=pool.map(stage2.optimise,[(*x,(k,'raw')) for x in J2],chunksize=1); o=pool.map(bst,[(*x,k,D[k]) for x in J2],chunksize=1); res[k]=(r,o)
                for n,q in(('rand',r),('oracle',o)): print(k,n,'best weights: dark %.1f S %.2f'%(np.mean([x['best'] for x in q]),(C-np.mean([x['best'] for x in q]))/(C-I)),'learned S %.2f'%((C-np.mean([x['learned'] for x in q]))/(C-I)),'converged',sum(x['converged'] for x in q),flush=True)
            json.dump(res,open('wiring_best.json','w'),default=float)
