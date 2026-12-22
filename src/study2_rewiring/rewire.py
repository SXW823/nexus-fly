"""Study 2: rewiring rules with K compass inputs per EPG. Wiring changes only between the 10 rounds. Criteria: provenance/preregistered_criteria.md
python rewire.py smoke | pilot 20 | main 100 | robust 50 20 | th 40
static  weights only
S1      synapses below TH x cap are replaced by random new partners
S0      as many replacements as S1, at random synapses
S1rev   as many replacements as S1, strongest synapses first
S2      removes like S1; new partners drawn by anticorrelation with the EPG
oracle  fixed wiring from the gate test
match   no rewiring; one multiplier sets the total strength to that of S1"""
from wiring import *
import os
ROUNDS=10; TH=float(os.environ.get('TH','.5')); G=['static','S1','S0','S1rev','S2','oracle','match']; AT=[1,3,10]
def fresh(rng,id_row):
    q=np.setdiff1d(np.arange(32),id_row); return rng.choice(q)
def one3(a):
    seed,other,P,KK,rep,at=a; m=Model(seed,P,False); Z=np.zeros((32,32)); L=ns(55); T1=ns(PAIR); nn=ns(30); TT=L+ROUNDS*T1; cap=1/P['gd']
    v,z=truth(55+ROUNDS*PAIR,np.random.default_rng([seed,3]),P['turn']); zo=truth(55+ROUNDS*PAIR,np.random.default_rng([other,3]),P['turn'])[1]; vv=v+P['sig']*av_noise(TT*DT,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]
    g1=m.vis(z); g1[:ns(30)]=0; g1+=m.nz(TT); n2=m.nz(TT); g2=m.cmp(z)+n2; gC=m.cmp(zo)+n2; full=ids(seed); r1,A0=(lambda o:(o[0][-1],o[1]))(m.go(m.r0,W0[0],Z,vv[:L],g1[:L],0*g1[:L],True,False))
    Rb,Ab,_=m.go(r1,A0,Z,vv[L:L+T1],g1[L:L+T1],0*g1[L:L+T1],True,False); refB=circ_mean(wrap(popvec(Rb[-K:])-z[L+T1-K:L+T1])); B=(Rb[-1],Ab,refB,z[L+T1-1])
    ideal=np.maximum(0,1-(m.cmp(PHI-refB)+m.base/32))/P['gd']; S={}
    s0=lambda id:[r1,A0,np.take_along_axis(W0[1],id,1),0.,0.,id.copy(),1.]
    def step(s,i,g,learn=True,sc=1.):
        p=slice(L+i*T1,L+(i+1)*T1); R,A,c=sim4(s[0],s[1],s[5],s[2],sc,vv[p],g1[p],g[p],True,learn,P['eta'],P['gd']); return R,[R[-1],A,c,circ_mean(wrap(popvec(R[-K:])-z[p][-K:])),float(R[-1].sum()<1e-6),s[5].copy(),sc]
    out={}
    S['C']=(step(s0(np.tile(np.arange(32),(32,1))),0,gC)[1],z[L+T1-1]); S['full']=(step(s0(np.tile(np.arange(32),(32,1))),0,g2)[1],z[L+T1-1]); S['I']=((B[0],Ab,ideal,refB,0.,np.tile(np.arange(32),(32,1)),1.),z[L+T1-1])
    for k in KK:
        cnt=[]; fin={}
        for g in G:
            rng=np.random.default_rng([seed,20,k,G.index(g)]); s=s0(wire(m,refB,k,120) if g=='oracle' else full[:,:k]); tot=0; sc=1.
            if g=='match': sc=fin['S1']/fin['static']; out[f'scale_{k}']=sc
            for i in range(ROUNDS):
                R,s=step(s,i,g2,sc=sc)
                if i+1 in at: S[f'{g}{k}_{i+1}']=([*s[:2],s[2].copy(),*s[3:5],s[5].copy(),sc],z[L+(i+1)*T1-1])
                if i==ROUNDS-1 or g in('static','oracle','match'): continue
                id,c=s[5],s[2]
                if g in('S1','S2'): kill=np.argwhere(c<TH*cap); n=len(kill)
                else: n=cnt[i]; fl=rng.permutation(32*k)[:n] if g=='S0' else np.argsort(-c.ravel(),kind='stable')[:n]; kill=np.stack(np.unravel_index(fl,(32,k)),1)
                if g=='S1': cnt.append(n)
                if g=='S2': E=R[::20]-R[::20].mean(0); Q=g2[L+i*T1:L+(i+1)*T1][::20]; Q=Q-Q.mean(0); co=np.maximum(0,-(E.T@Q)/(np.outer(np.linalg.norm(E,axis=0),np.linalg.norm(Q,axis=0))+1e-12))+1e-6
                tot+=n
                for a_,j in kill:
                    if g=='S2': p=co[a_].copy(); p[id[a_]]=0; new=rng.choice(32,p=p/p.sum())
                    else: new=fresh(rng,id[a_])
                    id[a_,j]=new; c[a_,j]=1.5*rng.uniform()/np.sqrt(1024/3)
            fin[g]=float(s[2].sum()); out[f'n_{g}{k}']=tot
            ang=np.degrees(abs(wrap(PHI[s[5]]-m.north-np.pi+s[3]-PHI[:,None]))); out[f'useful_{g}{k}']=float((ang>60).mean())
    D=defaultdict(list)
    for _ in range(rep):
        v_,dz,x=m.path(30); a1,a2=m.nz(nn),m.nz(nn)
        for key,(s,zl) in S.items():
            q=wrap(zl+dz-dz[0]); D['dark_'+key].append(err(run2(m,P,s,x,a1,m.cmp(q)+a2)[0],q,s[3]))
            if key.endswith('_10'): D['vis_'+key].append(err(run2(m,P,s,x,m.vis(q)+a1,a2)[0],q,s[3]))
        q=wrap(B[3]+dz-dz[0]); D['vis_B'].append(err(m.go(B[0],Ab,Z,x,m.vis(q)+a1,0*a2)[0],q,refB))
    return {**out,**{k:float(np.mean(x)) for k,x in D.items()}}
def judge3(X,KK,B=10000,show=False,at=AT):
    """RW1: S1 beats S0 (>0) and static (>0.05). RW2: vision error rises by less than min(5, half of B). RW3: S1 beats match (>0). All by 95% CI."""
    n=len(X['vis_B']); ix=np.random.default_rng(6).integers(0,n,(B,n)); b=lambda k:X[k][ix].mean(1); ci=lambda q:np.percentile(q,[2.5,97.5]).round(3).tolist(); C,I='dark_C','dark_I'; den=X[C].mean()-X[I].mean(); bd=b(C)-b(I); V={}
    for k in KK:
        d=lambda a,c:((X[f'dark_{c}{k}_10'].mean()-X[f'dark_{a}{k}_10'].mean())/den,ci((b(f'dark_{c}{k}_10')-b(f'dark_{a}{k}_10'))/bd)); p,q=d('S1','S0'),d('S1','static'); M=min(5,X['vis_B'].mean()/2); h=ci(b(f'vis_S1{k}_10')-b(f'vis_static{k}_10'))
        V[k]=dict(RW1='yes' if p[1][0]>0 and q[1][0]>.05 else 'no' if p[1][1]<0 or q[1][1]<.05 else 'unclear',RW2='yes' if h[1]<M else 'no' if h[0]>M else 'unclear',RW3='yes' if d('S1','match')[1][0]>0 else 'no' if d('S1','match')[1][1]<=0 else 'unclear',S1_match=d('S1','match'),S1_S0=p,S1_static=q,S1_rev=d('S1','S1rev'),S2_S1=d('S2','S1'),oracle_S1=d('oracle','S1'))
        if show:
            for g in G: print(f'{g}{k}',{t:(round((X[C].mean()-X[f"dark_{g}{k}_{t}"].mean())/den,2),ci((b(C)-b(f"dark_{g}{k}_{t}"))/bd)) for t in at},'dark %.1f vis %.1f'%(X[f'dark_{g}{k}_10'].mean(),X[f'vis_{g}{k}_10'].mean()),'replaced %.0f'%X[f'n_{g}{k}'].mean(),'inputs >60 deg away %.2f'%X[f'useful_{g}{k}'].mean())
            print(k,V[k])
    if show: print('C %.1f I %.1f full %.1f vis_B %.1f'%tuple(X[q].mean() for q in(C,I,'dark_full','vis_B')))
    return V
def go3(pool,b,n,P,KK,rep,at=AT):
    R=pool.map(one3,[(b+i,b+(i+1)%n,P,KK,rep,at) for i in range(n)],chunksize=1); return {k:np.array([r[k] for r in R]) for k in R[0]}
if __name__=="__main__":
    mode=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 0
    with Pool(4) as pool:
        if mode=='smoke': t=time.time(); X=go3(pool,30,4,D0,[4],1); print(round(time.time()-t,1),'s',{k:x.mean().round(2) for k,x in X.items() if k[0] in'nus'},all(np.isfinite(x).all() for x in X.values())); judge3(X,[4],100)
        elif mode in('pilot','main'): X=go3(pool,(12 if mode=='pilot' else 13)*10**6,N,D0,[2,4,8],6 if mode=='pilot' else 10); np.savez(f'rewire_{mode}.npz',**X); judge3(X,[2,4,8],show=True)
        elif mode=='th': # removal threshold TH
            X=go3(pool,15*10**6,N,D0,[2,4],6,[10]); judge3(X,[2,4],show=True,at=[10])
        else:
            rng=np.random.default_rng(20261223); res=[]; per=int(sys.argv[3])
            for j in range(N):
                P={k:x*rng.uniform(.75,1.25) for k,x in D0.items()}; X=go3(pool,14*10**6+1000*j,per,P,[2,4],4,[10]); V=judge3(X,[2,4],2000); res.append(dict(P=P,V=V,dark={k:float(x.mean()) for k,x in X.items()})); json.dump(res,open('rewire_robust.json','w'),default=float); print(j,flush=True)
            for k in(2,4):
                for h in('RW1','RW2','RW3'): print(k,h,{q:sum(r['V'][k][h]==q for r in res) for q in('yes','no','unclear')})
                for h in('S1_S0','S1_static','S1_match','S2_S1','oracle_S1'): x=[r['V'][k][h][0] for r in res]; print('  ',k,h,'median %.2f'%np.median(x),'sets >0:',sum(q>0 for q in x))
