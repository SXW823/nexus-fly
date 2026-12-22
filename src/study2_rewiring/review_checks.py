"""Post hoc checks at the original parameters. Criteria: provenance/preregistered_criteria.md
match 100: S1 versus strength-matched random wiring
   net   one multiplier for the network      epg   one multiplier per EPG
   dyn   per EPG, reset every round          fill  weights raised within the cap after round 10
flip 100: the compass mapping jumps by 180 or 90 deg after 10 rounds, then 10 more rounds
   static, S0, S1 (keeps rewiring), S1frz (S1 wiring, no more rewiring)"""
from rewire import *
@njit(cache=True,fastmath=True)
def sim5(r,W,id,c,sc,v,g1,g2,eta,gd,tau=0.05,al=-8.93,D=5.19,be=0.11,vr=3.64,dt=0.0025):
    T,N=g1.shape; K=id.shape[1]; r=r.copy(); W=W.copy(); c=c.copy(); R=np.zeros((T,N)); R[0]=r; q=np.zeros(N)
    for t in range(1,T):
        s=r.sum(); w=v[t]/vr
        for n in range(N):
            x=0.0; y=0.0
            for m in range(N): x+=W[n,m]*g1[t,m]
            for j in range(K): y+=c[n,j]*g2[t,id[n,j]]
            a=r[n-1]; b=r[(n+1)%N]; u=al*r[n]+D*(a+b)-w*.5*(b-a)-be*s-x-sc[n]*y+1.0
            q[n]=r[n]-r[n]*dt/tau+(u if u>0 else 0.0)*dt/tau
        r[:]=q; R[t]=r; e=eta*abs(v[t])
        for n in range(N):
            if r[n]==0: continue
            k=e*r[n]
            for m in range(N): W[n,m]=max(0.0,W[n,m]+k*(1.0-g1[t,m]-gd*W[n,m]))
            for j in range(K): c[n,j]=max(0.0,c[n,j]+k*(1.0-g2[t,id[n,j]]-gd*c[n,j]))
    return R,W,c
def fill(c,tot,cap):
    c=c.copy()
    for n in range(32):
        for _ in range(60):
            gap=min(tot[n],cap*c.shape[1])-c[n].sum()
            if gap<1e-9: break
            f=c[n]<cap-1e-12; w=c[n][f]+1e-6; c[n][f]=np.minimum(cap,c[n][f]+gap*w/w.sum())
    return c
def world(seed,other,P,TT):
    """Same construction (and random draws) as rewire.one3."""
    m=Model(seed,P,False); L=ns(55); n=L+TT; dur=n*DT; v,z=truth(dur,np.random.default_rng([seed,3]),P['turn']); zo=truth(dur,np.random.default_rng([other,3]),P['turn'])[1]; vv=v+P['sig']*av_noise(dur,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]
    g1=m.vis(z); g1[:ns(30)]=0; g1+=m.nz(n); n2=m.nz(n); R,A0,_=m.go(m.r0,W0[0],np.zeros((32,32)),vv[:L],g1[:L],0*g1[:L],True,False); return m,z,zo,vv,W0,g1,n2,R[-1],A0,L
def prune(rng,s,cap,n=None):
    id,c=s[5].copy(),s[2].copy(); K_=id.shape[1]; kill=np.argwhere(c<TH*cap) if n is None else np.stack(np.unravel_index(rng.permutation(32*K_)[:n],(32,K_)),1)
    for a_,j in kill: id[a_,j]=fresh(rng,id[a_]); c[a_,j]=1.5*rng.uniform()/np.sqrt(1024/3)
    s=list(s); s[2],s[5]=c,id; return s,len(kill)
def sharedCI(m,P,z,zo,vv,W0,g1,n2,r1,A0,L):
    T1=ns(PAIR); p=slice(L,L+T1); al=np.tile(np.arange(32),(32,1)); R,A,c=sim4(r1,A0,al,W0[1],1.,vv[p],g1[p],m.cmp(zo)[p]+n2[p],True,True,P['eta'],P['gd']); rf=lambda R:circ_mean(wrap(popvec(R[-K:])-z[p][-K:])); C=(R[-1],A,c,rf(R),0.,al,1.)
    Rb,Ab,_=m.go(r1,A0,np.zeros((32,32)),vv[p],g1[p],0*g1[p],True,False); I=(Rb[-1],Ab,np.maximum(0,1-(m.cmp(PHI-rf(Rb))+m.base/32))/P['gd'],rf(Rb),0.,al,1.); return C,I,z[L+T1-1]
def ma(a):
    seed,other,P,rep=a; T1=ns(PAIR); w=world(seed,other,P,ROUNDS*T1); m,z,zo,vv,W0,g1,n2,r1,A0,L=w; cap=1/P['gd']; g2=m.cmp(z)+n2; full=ids(seed); C,I,zc=sharedCI(m,P,z,zo,vv,W0,g1,n2,r1,A0,L); S={'C':(C,zc),'I':(I,zc)}; out={}
    def step(s,i,sc):
        p=slice(L+i*T1,L+(i+1)*T1); R,A,c=sim5(s[0],s[1],s[5],s[2],sc,vv[p],g1[p],g2[p],P['eta'],P['gd']); return [R[-1],A,c,circ_mean(wrap(popvec(R[-K:])-z[p][-K:])),0.,s[5],sc]
    zl=z[-1]; one=np.ones(32)
    for k in(2,4):
        s0=[r1,A0,np.take_along_axis(W0[1],full[:,:k],1),0.,0.,full[:,:k].copy(),one]; rng=np.random.default_rng([seed,20,k,1]); s=s0; tot=[]
        for i in range(ROUNDS):
            s=step(s,i,one); tot.append(s[2].sum(1))
            if i<ROUNDS-1: s,_=prune(rng,s,cap)
        S[f'S1{k}']=(s,zl); t=s0
        for i in range(ROUNDS): t=step(t,i,one)
        S[f'static{k}']=(t,zl); T=tot[-1]; f=list(t); f[2]=fill(t[2],T,cap); S[f'fill{k}']=(f,zl); out[f'fillerr{k}']=float((abs(f[2].sum(1)-T)/cap).mean()); out[f'S1over{k}']=float((s[2]>1.001*cap).mean()); out[f'S1overtot{k}']=float((s[2].sum()-np.minimum(s[2],cap).sum())/s[2].sum())
        for g,sc in(('net',one*T.sum()/t[2].sum()),('epg',T/np.maximum(t[2].sum(1),1e-3*cap)),('dyn',one)):
            u=s0
            for i in range(ROUNDS):
                u=step(u,i,sc)
                if g=='dyn': sc=tot[i]/np.maximum(u[2].sum(1),1e-3*cap)
            u[6]=sc; S[f'{g}{k}']=(u,zl); e=u[2]*sc[:,None]/cap; out[f'x_{g}{k}']=float((e>1).mean()); out[f'max_{g}{k}']=float(e.max()); out[f'tot_{g}{k}']=float((u[2].sum(1)*sc).sum()/T.sum()); out[f'sc_{g}{k}']=float(sc.mean())
    D=defaultdict(list); nn=ns(30)
    for _ in range(rep):
        v_,dz,x=m.path(30); a1,a2=m.nz(nn),m.nz(nn)
        for key,(s,z0) in S.items(): q=wrap(z0+dz-dz[0]); sc=np.ones(32)*s[6]; D['dark_'+key].append(err(sim5(s[0],s[1],s[5],s[2],sc,x,a1,m.cmp(q)+a2,0.,1.)[0],q,s[3]))
    return {**out,**{k:float(np.mean(x)) for k,x in D.items()}}
AFT=[0,1,2,3,5,10]
def fl(a):
    seed,other,P,rep=a; T1=ns(PAIR); m,z,zo,vv,W0,g1,n2,r1,A0,L=world(seed,other,P,2*ROUNDS*T1); cap=1/P['gd']; full=ids(seed); C,I,zc=sharedCI(m,P,z,zo,vv,W0,g1,n2,r1,A0,L); S={'C':(C,zc,0.),'I':(I,zc,0.)}; out={}
    def step(s,i,g2):
        p=slice(L+i*T1,L+(i+1)*T1); R,A,c=sim4(s[0],s[1],s[5],s[2],1.,vv[p],g1[p],g2[p],True,True,P['eta'],P['gd']); return [R[-1],A,c,circ_mean(wrap(popvec(R[-K:])-z[p][-K:])),0.,s[5],1.]
    g0=m.cmp(z)+n2; zt=lambda j:z[L+j*T1-1]
    for k in(2,4):
        s0=[r1,A0,np.take_along_axis(W0[1],full[:,:k],1),0.,0.,full[:,:k].copy(),1.]; pre={}; cnt=[]
        for g in('S1','S0','static'):
            rng=np.random.default_rng([seed,30,k,'S1 S0 static'.split().index(g)]); s=s0
            for i in range(ROUNDS):
                s=step(s,i,g0)
                if g=='S1' and i<ROUNDS-1: s,n=prune(rng,s,cap); cnt.append(n)
                if g=='S0' and i<ROUNDS-1: s,_=prune(rng,s,cap,cnt[i])
            pre[g]=s; S[f'{g}{k}_pre']=(s,zt(ROUNDS),0.)
        pre['S1frz']=pre['S1']
        for d in(180,90):
            r=np.radians(d); gd_=m.cmp(z+r)+n2; c2=[]
            for g in('S1','S1frz','S0','static'):
                rng=np.random.default_rng([seed,31,k,d,('S1','S1frz','S0','static').index(g)]); s=pre[g]; S[f'{g}{k}_{d}_0']=(s,zt(ROUNDS),r); rf0=s[3]
                for i in range(ROUNDS):
                    s=step(s,ROUNDS+i,gd_)
                    if i+1 in AFT: S[f'{g}{k}_{d}_{i+1}']=(s,zt(ROUNDS+i+1),r); out[f'move_{g}{k}_{d}_{i+1}']=float(np.degrees(abs(wrap(s[3]-rf0))))
                    if i<ROUNDS-1:
                        if g=='S1': s,n=prune(rng,s,cap); c2.append(n)
                        if g=='S0': s,_=prune(rng,s,cap,c2[i])
    D=defaultdict(list); nn=ns(30)
    for _ in range(rep):
        v_,dz,x=m.path(30); a1,a2=m.nz(nn),m.nz(nn)
        for key,(s,z0,r) in S.items():
            q=wrap(z0+dz-dz[0]); D['dark_'+key].append(err(run2(m,P,s,x,a1,m.cmp(q+r)+a2)[0],q,s[3]))
            if key.endswith(('_1','_10','pre')): D['vis_'+key].append(err(run2(m,P,s,x,m.vis(q)+a1,a2)[0],q,s[3]))
    return {**out,**{k:float(np.mean(x)) for k,x in D.items()}}
if __name__=="__main__":
    mode,N=sys.argv[1],int(sys.argv[2])
    with Pool(4) as pool: R=pool.map(ma if mode=='match' else fl,[((13 if mode=='match' else 17)*10**6+i,(13 if mode=='match' else 17)*10**6+(i+1)%max(N,100),D0,10 if mode=='match' else 5) for i in range(N)],chunksize=1)
    X={k:np.array([r[k] for r in R]) for k in R[0]}; np.savez(f'review_{mode}{"" if N>=100 else "_smoke"}.npz',**X); ix=np.random.default_rng(8).integers(0,N,(10000,N)); b=lambda k:X['dark_'+k][ix].mean(1); mu=lambda k:X['dark_'+k].mean(); den=mu('C')-mu('I'); bd=b('C')-b('I'); ci=lambda q:np.percentile(q,[2.5,97.5]).round(3).tolist(); S=lambda k:(round((mu('C')-mu(k))/den,2),ci((b('C')-b(k))/bd)); d=lambda a,c:(round((mu(c)-mu(a))/den,3),ci((b(c)-b(a))/bd))
    print('C %.1f I %.1f'%(mu('C'),mu('I')))
    if mode=='match':
        if N>=100: O=np.load('rewire_main.npz'); print('reproduces main: S1 total diff',[round(X[f'dark_S1{k}'].mean()-O[f'dark_S1{k}_10'].mean(),2) for k in(2,4)],'static',[round(X[f'dark_static{k}'].mean()-O[f'dark_static{k}_10'].mean(),2) for k in(2,4)])
        for k in(2,4):
            for g in('static','S1','net','epg','dyn','fill'): print(f'{g}{k}','S',S(f'{g}{k}'),*(['S1 minus it',d(f'S1{k}',f'{g}{k}')] if g!='S1' else []),*([f'scale %.2f, synapses over cap %.2f, largest %.2f x cap, total/S1 %.2f'%tuple(X[f'{q}_{g}{k}'].mean() for q in('sc','x','max','tot'))] if g in('net','epg','dyn') else []))
            print('fill: mean missing total per EPG (in caps)',X[f'fillerr{k}'].mean().round(3),'| S1 synapses above cap',X[f'S1over{k}'].mean().round(3),'their excess as share of S1 total',X[f'S1overtot{k}'].mean().round(4))
    else:
        for k in(2,4):
            print('before',{g:S(f'{g}{k}_pre') for g in('static','S0','S1')})
            for a in(180,90):
                for g in('static','S0','S1frz','S1'): print(k,a,f'{g:6s}',{t:S(f'{g}{k}_{a}_{t}')[0] for t in AFT},'vis pre/1/10',[X[q].mean().round(1) for q in(f"vis_{'S1' if g=='S1frz' else g}{k}_pre",f'vis_{g}{k}_{a}_1',f'vis_{g}{k}_{a}_10')],'offset moved',[X[f'move_{g}{k}_{a}_{t}'].mean().round(0) for t in(1,10)])
                e=lambda g:sum(b(f'{g}{k}_{a}_{t}') for t in(1,2,3))/3; print('   rounds 1-3: S1frz-static',ci((e('static')-e('S1frz'))/bd),'S1-static',ci((e('static')-e('S1'))/bd),'| round 10: S1frz-static',d(f'S1frz{k}_{a}_10',f'static{k}_{a}_10'),'S1-static',d(f'S1{k}_{a}_10',f'static{k}_{a}_10'),'S1-S0',d(f'S1{k}_{a}_10',f'S0{k}_{a}_10'))
