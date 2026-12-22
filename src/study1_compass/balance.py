"""Inhibition-balance treatments P0-P3. Criteria: provenance/preregistered_criteria.md
python balance.py check 100 | main 100 | robust 50 20 | smoke
Group B is the untreated network. If E_C - E_I < 45 deg the task has no range and H1 counts as 'no'."""
import sys, json
from main import *
VAR=[('P0',0,10.),('P1',1,10.),('P2',2,10.),('P3',3,10.),('P3_2',3,2.),('P3_50',3,50.)]
@njit(cache=True)
def sim3(r,h,fb,W,W2,v,g1,g2,l1,l2,ad,mode,cap,fs,th,eta,gd,tau=0.05,al=-8.93,D=5.19,be=0.11,vr=3.64,dt=0.0025):
    T,N=g1.shape; r=r.copy(); h=h.copy(); fb=fb.copy(); W=W.copy(); W2=W2.copy(); R=np.zeros((T,N)); R[0]=r; q=np.zeros(N)
    for t in range(1,T):
        s=r.sum(); w=v[t]/vr
        for n in range(N):
            x=0.0; tot=0.0
            for m in range(N): x+=W[n,m]*g1[t,m]+W2[n,m]*g2[t,m]; tot+=W[n,m]+W2[n,m]
            k=1.0
            if mode==1: k=0.5
            elif mode==2: k=min(1.0,cap[n]/tot) if tot>0 else 1.0
            elif mode==3: k=h[n]
            a=r[n-1]; b=r[(n+1)%N]; u=al*r[n]+D*(a+b)-w*.5*(b-a)-be*s-k*x+1.0
            q[n]=r[n]-r[n]*dt/tau+(u if u>0 else 0.0)*dt/tau
        r[:]=q; R[t]=r
        if ad and mode==3:
            for n in range(N):
                fb[n]+=(r[n]-fb[n])*dt/th; h[n]=min(2.0,max(0.1,h[n]+h[n]*(fb[n]/fs[n]-1)*dt/th))
        if l1 or l2:
            e=eta*abs(v[t])
            for n in range(N):
                if r[n]==0: continue
                k=e*r[n]
                for m in range(N):
                    if l1: W[n,m]=max(0.0,W[n,m]+k*(1.0-g1[t,m]-gd*W[n,m]))
                    if l2: W2[n,m]=max(0.0,W2[n,m]+k*(1.0-g2[t,m]-gd*W2[n,m]))
    return R,W,W2,h,fb
def one(a):
    seed,other,P,rep,full,var=a; m=Model(seed,P,False); one32=np.ones(32); Z=np.zeros((32,32)); T=30; nn=ns(T)
    b=np.cumsum([ns(30),ns(25),ns(PAIR)]); n=b[-1]; v,z=heading(seed,P); zo=heading(other,P)[1]
    vv=v+P['sig']*av_noise(n*DT,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]
    g1=m.vis(z); g1[:b[0]]=0; g1+=m.nz(n); N2=m.nz(n); O=np.zeros((n,32)); pre=slice(0,b[1]); pa=slice(b[1],n)
    R,A0,_=m.go(m.r0,W0[0],Z,vv[pre],g1[pre],O[pre],True,False); r1=R[-1]; own=R[-ns(20):].mean(0); fs=np.full(32,R[-ns(20):].mean()); cap=A0.sum(1)
    ref=lambda R:circ_mean(wrap(popvec(R[-K:])-z[-K:]))
    Rb,Ab,_=m.go(r1,A0,Z,vv[pa],g1[pa],O[pa],True,False); B=(Rb[-1],Ab,Z,one32,fs,ref(Rb))
    true=m.cmp(z)[pa]; rnd=m.rng.uniform(0,1,true.shape); rnd*=true.sum(1).mean()/rnd.sum(1,keepdims=True); sig=dict(A=true,C=m.cmp(zo)[pa],H=rnd)
    ideal=np.maximum(0,1-(m.cmp(PHI-B[5])+m.base/32))/P['gd']
    def go(M,s,v,x,y,l1=False,l2=False,ad=False): return sim3(s[0],s[3],s[4],s[1],s[2],v,x,y,l1,l2,ad,M[1],cap,fs,M[2],P['eta'],P['gd'])
    st={}; out={'P0|occ_min':[own.min()/own.mean()]}
    keff=lambda M,W,C,h:0.5 if M[1]==1 else np.minimum(1,cap/(W.sum(1)+C.sum(1))).mean() if M[1]==2 else h.mean() if M[1]==3 else 1.0
    for M in var:
        for g in'ACH':
            R,A,C,h,fb=go(M,(r1,A0,W0[1],one32,fs),vv[pa],g1[pa],sig[g]+N2[pa],True,True,True); st[M[0],g]=(R[-1],A,C,h,fb,ref(R))
            if g=='A': s=R.sum(1); out[M[0]+'|silent']=[s[-1]<1e-6]; out[M[0]+'|ever']=[s.min()<1e-6]; out[M[0]+'|gain0']=[keff(M,A,C,h)]
        h=one32
        if M[1]==3: # ideal wiring: let the gain settle, weights fixed
            v_,dz,x=m.path(PAIR); q=wrap(z[-1]+dz-dz[0]); L=len(q); h=go(M,(B[0],Ab,ideal,one32,fs),x,m.vis(q)+m.nz(L),m.cmp(q)+m.nz(L),ad=True)[3]
        st[M[0],'I']=(B[0],Ab,ideal,h,fs,B[5])
    e=lambda R,q,rf:np.degrees(abs(wrap(popvec(R)-q-rf))).mean(); add=lambda k,x:out.setdefault(k,[]).append(x)
    for i in range(rep):
        v_,dz,x=m.path(T); q=wrap(z[-1]+dz-dz[0]); n1,n2=m.nz(nn),m.nz(nn); V=m.vis(q)+n1; Q=m.cmp(q)+n2
        eb=e(m.go(B[0],Ab,Z,x,V,n2*0)[0],q,B[5])
        for M in var:
            add(M[0]+'|vis_B',eb)
            for g in'ACI': s=st[M[0],g]; add(M[0]+'|dark_'+g,e(go(M,s,x,n1,Q)[0],q,s[5]))
            for g in'AH': s=st[M[0],g]; add(M[0]+'|vis_'+g,e(go(M,s,x,V,n2)[0],q,s[5]))
    sh={M[0]:[] for M in var}
    for p in ROT:
        v_,dz,x=m.path(T); q=wrap(z[-1]+dz-dz[0]); zz=q.copy(); zz[nn//2:]+=p; n1,Q=m.nz(nn),m.cmp(zz)+m.nz(nn)
        for M in var:
            d=popvec(go(M,st[M[0],'A'],x,n1,Q)[0])-q; sh[M[0]].append(wrap(circ_mean(d[-K:])-circ_mean(d[nn//2-K:nn//2])))
    for M in var: out[M[0]+'|gain_A']=[float(np.dot(ROT,sh[M[0]])/np.dot(ROT,ROT))]
    if full:
        for M in var:
            for still,hz in((0,0),(1,0))+(((0,1),) if M[1]==3 else ()):
                s=st[M[0],'A']; c=s; done=0; zl=z[-1]
                for k in((10,) if still or hz else MULT[1:]):
                    v_,dz,x=m.path((k-done)*PAIR,still=bool(still)); q=np.full(len(x),zl) if still else wrap(zl+dz-dz[0]); L=len(q)
                    R,_,C,h,fb=go(M,c,x,m.vis(q)+m.nz(L),m.nz(L),False,True,not hz); c=(R[-1],s[1],C,h,fb,s[5]); zl=q[-1]; done=k; tag=('still' if still else str(k))+('fixgain' if hz else ''); out[f'{M[0]}|gain_t{tag}']=[keff(M,s[1],C,h)]
                    for i in range(4):
                        v_,dz,x=m.path(T); q2=wrap(zl+dz-dz[0]); add(f'{M[0]}|dark_t{tag}',e(go(M,c,x,m.nz(nn),m.cmp(q2)+m.nz(nn))[0],q2,s[5]))
    return {k:float(np.mean(x)) for k,x in out.items()}
def batch3(pool,seeds,P,rep,full,var=VAR):
    L=pool.map(one,[(int(s),int(seeds[(i+1)%len(seeds)]),P,rep,full,var) for i,s in enumerate(seeds)],chunksize=1); return {k:np.array([x[k] for x in L]) for k in L[0]}
def judge(X,name,B=10000):
    D={k.split('|')[1]:x for k,x in X.items() if k.startswith(name+'|')}; full='dark_t10' in D
    if not full: D['dark_t10']=D['dark_A']
    V,pt,ci,S=verdict(D,B); h1=V['H1'][0]
    if pt['dark_C']-pt['dark_I']<45: h1='no'
    return h1,V['H3'][0],V,pt
def checkone(a):
    """Vision only with the mechanism active: Stage 0 items 1 and 3."""
    seed,P=a; o=[]
    for M in(('P0',0,10.),('P2',2,10.),('P3',3,10.),('P3_2',3,2.),('P3_50',3,50.)):
        for amp in(1.,2.):
            m=Model(seed,dict(P,amp=amp),False); v,z,x=m.path(150); a_,c=ns(55),ns(120); g=m.vis(z); g[:ns(30)]=0; g+=m.nz(len(z)); O=g*0; W=m.rng.uniform(0,1,(32,32)); W*=1.5/np.linalg.norm(W); Z=np.zeros((32,32))
            R,A,_=m.go(m.r0,W,Z,x[:a_],g[:a_],O[:a_],True,False); fs=np.full(32,R[-ns(20):].mean()); cap=A.sum(1); h=np.ones(32)
            f=lambda r,A,h,fb,s,l:sim3(r,h,fb,A,Z,x[s],g[s],O[s],l,False,l,M[1],cap,fs,M[2],P['eta'],P['gd'])
            R,A,_,h,fb=f(R[-1],A,h,fs,slice(a_,c),True); R=f(R[-1],A,h,fb,slice(c,len(z)),False)[0]
            ra=make_network(); q=np.array([ra.determine_features_basic(ydata=y) for y in R[::200]]); o.append([tracking_error(popvec(R),z[c:]),q[:,0].mean(),np.degrees(q[:,1].mean())])
    return o
def summary(res):
    """Paired treatment comparisons over parameter sets (exact p, uncorrected). S is clipped to 0-1, or 0 without task range."""
    from scipy.stats import binomtest
    ok={q[0]:np.array([r[q[0]]['H1']=='yes'==r[q[0]]['H3'] for r in res]) for q in VAR}
    S={k:np.array([np.clip(r[k]['S'],0,1) if r[k]['EC']-r[k]['EI']>=45 else 0 for r in res]) for k in ok}; L={k:np.array([r[k]['silent'] for r in res]) for k in ok}
    rng=np.random.default_rng(2); ix=rng.integers(0,len(res),(10000,len(res))); ci=lambda d:(round(float(d.mean()),3),np.percentile(d[ix].mean(1),[2.5,97.5]).round(3).tolist())
    for a,b in(('P2','P1'),('P3','P1'),('P3','P2'),('P1','P0'),('P2','P0'),('P3','P0')):
        u,w=int((ok[a]&~ok[b]).sum()),int((ok[b]&~ok[a]).sum()); p=binomtest(u,u+w).pvalue if u+w else 1.0
        print(f'{a} vs {b}: only {a} passes {u}, only {b} passes {w}, exact p {p:.4f}; S diff',ci(S[a]-S[b]),'silent diff',ci(L[a]-L[b]))
if __name__=="__main__":
    mode=sys.argv[1]; f=lambda x:np.round(np.asarray(x,float),2).tolist()
    with Pool(4) as pool:
        if mode=='smoke':
            m=Model(1,D0,False); v,z,x=m.path(20); g,g2=m.vis(z)+m.nz(len(z)),m.cmp(z)+m.nz(len(z)); W=m.rng.uniform(0,.05,(32,32)); o=np.ones(32)
            a=m.go(m.r0,W,W,x,g,g2,True,True); b=sim3(m.r0,o,o,W,W,x,g,g2,True,True,True,0,o,o,10.,5e-5,17.); print('P0 equals verified simulator',[abs(p-q).max() for p,q in zip(a,b)])
            b=sim3(m.r0,o,o,W,W,x,g,g2,True,True,True,2,o*1e9,o,10.,5e-5,17.); print('P2 with unlimited budget equals P0',abs(a[0]-b[0]).max())
            X=batch3(pool,np.arange(4)+50,D0,1,True); print('finite',all(np.isfinite(y).all() for y in X.values())); [judge(X,q[0],100) for q in VAR]
        elif mode=='check':
            X=np.array(pool.map(checkone,[(7*10**6+i,D0) for i in range(int(sys.argv[2]))],chunksize=2)); np.savez('balance_check.npz',X=X)
            for i,nme in enumerate(['P0','P2','P3','P3_2','P3_50']): print(nme,'error amp2 %.1f'%X[:,2*i+1,0].mean(),'height 1->2',f(X[:,2*i:2*i+2,1].mean(0)),'width',f(X[:,2*i:2*i+2,2].mean(0)))
        elif mode=='main':
            X=batch3(pool,np.arange(int(sys.argv[2]))+5*10**6,D0,10,True); np.savez('balance_main.npz',**X); rng=np.random.default_rng(1); ix=rng.integers(0,len(X['P0|vis_B']),(10000,len(X['P0|vis_B'])))
            for q in VAR:
                h1,h3,V,pt=judge(X,q[0]); print(q[0],'H1',h1,f(V['H1'][1]),f(V['H1'][2]),'gain',f(V['H1'][3]),f(V['H1'][4]),'| H3',h3,[f(y) for y in V['H3'][1:]],'| H4',V['H4'][0],f(V['H4'][1]),f(V['H4'][2])); print('   ',{k:round(x,2) for k,x in pt.items()})
                d=(X[q[0]+'|dark_A']-X['P0|dark_A'])[ix].mean(1)/(X['P0|dark_C'][ix].mean(1)-X['P0|dark_I'][ix].mean(1)); print('    K2 loss of S vs P0',f(d.mean()),f(np.percentile(d,[2.5,97.5])))
        else:
            n,per=int(sys.argv[2]),int(sys.argv[3]); rng=np.random.default_rng(424242); res=[]
            for j in range(n):
                P={k:x*rng.uniform(.75,1.25) for k,x in D0.items()}; X=batch3(pool,np.arange(per)+6*10**6+1000*j,P,4,False); r=dict(P=P)
                for q in VAR: h1,h3,V,pt=judge(X,q[0],2000); r[q[0]]=dict(H1=h1,H3=h3,S=V['H1'][1],gain=pt['gain_A'],dB=V['H3'][1],dH=V['H3'][3],silent=pt['silent'],ever=pt['ever'],EC=pt['dark_C'],EI=pt['dark_I'])
                res.append(r); json.dump(res,open('balance_robust.json','w'),default=float); print(j,flush=True)
            summary(res)
            for q in VAR: print(q[0],'both',sum(r[q[0]]['H1']=='yes'==r[q[0]]['H3'] for r in res),'H1',sum(r[q[0]]['H1']=='yes' for r in res),'H3',sum(r[q[0]]['H3']=='yes' for r in res),'mean silent',round(np.mean([r[q[0]]['silent'] for r in res]),2),'ever',round(np.mean([r[q[0]]['ever'] for r in res]),2))
