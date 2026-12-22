"""Study 1, Stage 2: number K of compass connections per EPG. Criteria: provenance/preregistered_criteria.md
python stage2.py smoke | main 100 | robust 50 20 | opt 20
raw: fixed synapse cap. comp: every compass synapse 32/K times stronger.
Score S = (E_C32-E_x)/(E_C32-E_I32), with C and I at full density."""
import sys, json, time
from main import *
KS=[32,16,8,4,2,1]; CON=[(32,'raw')]+[(k,v) for k in KS[1:] for v in('raw','comp')]
nm=lambda c:f'{c[1]}{c[0]}'
@njit(cache=True,fastmath=True)
def sim4(r,W,id,c,sc,v,g1,g2,l1,l2,eta,gd,tau=0.05,al=-8.93,D=5.19,be=0.11,vr=3.64,dt=0.0025):
    T,N=g1.shape; K=id.shape[1]; r=r.copy(); W=W.copy(); c=c.copy(); R=np.zeros((T,N)); R[0]=r; q=np.zeros(N)
    for t in range(1,T):
        s=r.sum(); w=v[t]/vr
        for n in range(N):
            x=0.0; y=0.0
            for m in range(N): x+=W[n,m]*g1[t,m]
            for j in range(K): y+=c[n,j]*g2[t,id[n,j]]
            a=r[n-1]; b=r[(n+1)%N]; u=al*r[n]+D*(a+b)-w*.5*(b-a)-be*s-x-sc*y+1.0
            q[n]=r[n]-r[n]*dt/tau+(u if u>0 else 0.0)*dt/tau
        r[:]=q; R[t]=r
        if l1 or l2:
            e=eta*abs(v[t])
            for n in range(N):
                if r[n]==0: continue
                k=e*r[n]
                if l1:
                    for m in range(N): W[n,m]=max(0.0,W[n,m]+k*(1.0-g1[t,m]-gd*W[n,m]))
                if l2:
                    for j in range(K): c[n,j]=max(0.0,c[n,j]+k*(1.0-g2[t,id[n,j]]-gd*c[n,j]))
    return R,W,c
def ids(seed):
    """Nested random connections: the first K entries of one random order per EPG."""
    e=np.random.default_rng([seed,9]); return np.array([e.permutation(32) for _ in range(32)])
def setup(seed,other,P,con,groups='ACI'):
    m=Model(seed,P,False); Z=np.zeros((32,32)); b=np.cumsum([ns(30),ns(25),ns(PAIR)]); n=b[-1]; v,z=heading(seed,P); zo=heading(other,P)[1]
    vv=v+P['sig']*av_noise(n*DT,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]
    g1=m.vis(z); g1[:b[0]]=0; g1+=m.nz(n); N2=m.nz(n); O=np.zeros((n,32)); pre=slice(0,b[1]); pa=slice(b[1],n)
    R,A0,_=m.go(m.r0,W0[0],Z,vv[pre],g1[pre],O[pre],True,False); r1=R[-1]; ref=lambda R:circ_mean(wrap(popvec(R[-K:])-z[-K:]))
    Rb,Ab,_=m.go(r1,A0,Z,vv[pa],g1[pa],O[pa],True,False); B=(Rb[-1],Ab,ref(Rb))
    ideal=np.maximum(0,1-(m.cmp(PHI-B[2])+m.base/32))/P['gd']; full=ids(seed); sig=dict(A=m.cmp(z)[pa],C=m.cmp(zo)[pa]); st={}
    for k,ver in con:
        id=full[:,:k].copy(); sc=32/k if ver=='comp' else 1.0; tk=lambda M:np.take_along_axis(M,id,1)
        for g in groups:
            if g=='I': s=(B[0],Ab,tk(ideal),B[2],0.0)
            else: R,A,c=sim4(r1,A0,id,tk(W0[1]),sc,vv[pa],g1[pa],sig[g]+N2[pa],True,True,P['eta'],P['gd']); s=(R[-1],A,c,ref(R),float(R[-1].sum()<1e-6))
            st[nm((k,ver)),g]=(*s,id,sc)
    return m,z,B,st
def run2(m,P,s,x,a,b,l2=False): return sim4(s[0],s[1],s[5],s[2],s[6],x,a,b,False,l2,P['eta'],P['gd'])
def err(R,q,rf): return np.degrees(abs(wrap(popvec(R)-q-rf))).mean()
def one2(a):
    seed,other,P,con,rep=a; m,z,B,st=setup(seed,other,P,con); T=30; nn=ns(T); out={}; add=lambda k,x:out.setdefault(k,[]).append(x); Z=np.zeros((32,32))
    for (c,g),s in st.items():
        if g=='A': add(c+'|silent',s[4])
    for i in range(rep):
        v_,dz,x=m.path(T); q=wrap(z[-1]+dz-dz[0]); n1,n2=m.nz(nn),m.nz(nn); V=m.vis(q)+n1; Q=m.cmp(q)+n2
        add('vis_B',err(m.go(B[0],B[1],Z,x,V,n2*0)[0],q,B[2]))
        for (c,g),s in st.items():
            add(f'{c}|dark_{g}',err(run2(m,P,s,x,n1,Q)[0],q,s[3]))
            if g=='A': add(c+'|vis_A',err(run2(m,P,s,x,V,n2)[0],q,s[3]))
    sh=[]; s=st['raw32','A']
    for p in ROT:
        v_,dz,x=m.path(T); q=wrap(z[-1]+dz-dz[0]); zz=q.copy(); zz[nn//2:]+=p; d=popvec(run2(m,P,s,x,m.nz(nn),m.cmp(zz)+m.nz(nn))[0])-q; sh.append(wrap(circ_mean(d[-K:])-circ_mean(d[nn//2-K:nn//2])))
    out['gain']=[float(np.dot(ROT,sh)/np.dot(ROT,ROT))]
    # H4 at full density: 10x pairing time without a compass signal
    v_,dz,x=m.path(10*PAIR); q=wrap(z[-1]+dz-dz[0]); L=len(q); R,_,c=run2(m,P,s,x,m.vis(q)+m.nz(L),m.nz(L),True); f=(R[-1],s[1],c,*s[3:])
    for i in range(rep):
        v_,dz,x=m.path(T); q2=wrap(q[-1]+dz-dz[0]); add('dark_t10',err(run2(m,P,f,x,m.nz(nn),m.cmp(q2)+m.nz(nn))[0],q2,s[3]))
    return {k:float(np.mean(x)) for k,x in out.items()}
def batch2(pool,seeds,P,con,rep):
    L=pool.map(one2,[(int(s),int(seeds[(i+1)%len(seeds)]),P,con,rep) for i,s in enumerate(seeds)],chunksize=1); return {k:np.array([x[k] for x in L]) for k in L[0]}
def judge2(X,B=10000):
    rng=np.random.default_rng(12345); n=len(X['gain']); ix=rng.integers(0,n,(B,n)); b=lambda x:np.asarray(x)[ix].mean(1); c=lambda q:np.percentile(q,[2.5,97.5]); C,I=X['raw32|dark_C'],X['raw32|dark_I']
    S=lambda x:((C.mean()-x.mean())/(C.mean()-I.mean()),c((b(C)-b(x))/(b(C)-b(I)))); T={nm(k):S(X[nm(k)+'|dark_A']) for k in CON if nm(k)+'|dark_A' in X}; full=T['raw32']; norange=C.mean()-I.mean()<45
    def h2(v):
        L=[full]+[T[f'{v}{k}'] for k in KS[1:]]
        if full[1][1]<.5 or norange: return 'no',None
        if all(x[1][0]>.5 for x in L): return 'no',None
        if full[1][0]>.5:
            j=len(L)
            while j>0 and L[j-1][1][1]<.5: j-=1
            if j<len(L): return 'yes',KS[j]
        return 'unclear',None
    r,p=h2('raw'),h2('comp'); g=c(b(X['gain'])); M=min(5,X['vis_B'].mean()/2); d=c(b(X['raw32|vis_A'])-b(X['vis_B'])); f=c((b(X['dark_t10'])-b(X['raw32|dark_A']))/(b(C)-b(I)))
    tri=lambda lo,hi,t:'yes' if lo>t else 'no' if hi<t else 'unclear'
    return dict(H1='no' if norange or full[1][1]<.5 or g[1]<.8 else 'yes' if full[1][0]>.5 and g[0]>.8 else 'unclear',H3B='yes' if d[1]<M else 'no' if d[0]>M else 'unclear',H4=tri(*f,.2),H2=r[0] if r[0]==p[0] else 'unclear',raw=r,comp=p),T,dict(gain=g,visdiff=d,forget=f)
# ---------- best weights: projected Adam ----------
@njit(cache=True,fastmath=True)
def grad(r0,id,c,sc,G1,g2,v,tg,cs,sn,tau=0.05,al=-8.93,D=5.19,be=0.11,vr=3.64,dt=0.0025):
    """Loss mean(1-cos(decoded-target)) and its exact gradient in c. G1 = visual-channel current per EPG (precomputed)."""
    T,N=G1.shape; K=id.shape[1]; R=np.zeros((T,N)); R[0]=r0; on=np.zeros((T,N)); h=dt/tau; loss=0.0
    for t in range(1,T):
        r=R[t-1]; s=r.sum(); w=v[t]/vr
        for n in range(N):
            y=0.0
            for j in range(K): y+=c[n,j]*g2[t,id[n,j]]
            a=r[n-1]; b=r[(n+1)%N]; u=al*r[n]+D*(a+b)-w*.5*(b-a)-be*s-G1[t,n]-sc*y+1.0
            if u>0: on[t,n]=1.0
            R[t,n]=r[n]*(1-h)+(u*h if u>0 else 0.0)
    g=np.zeros_like(c); l=np.zeros(N); q=np.zeros(N)
    for t in range(T-1,0,-1):
        r=R[t]; X=0.0; Y=0.0
        for n in range(N): X+=r[n]*cs[n]; Y+=r[n]*sn[n]
        M2=X*X+Y*Y; M=np.sqrt(M2); ct=np.cos(tg[t]); st=np.sin(tg[t])
        if M>1e-3:
            loss+=1-(X*ct+Y*st)/M; dl=(Y*ct-X*st)/M
            for n in range(N): l[n]+=dl*(X*sn[n]-Y*cs[n])/M2/T
        else: loss+=1
        w=v[t]/vr; S=0.0
        for n in range(N): q[n]=l[n]*on[t,n]*h; S+=q[n]
        for n in range(N):
            if q[n]!=0:
                for j in range(K): g[n,j]-=q[n]*sc*g2[t,id[n,j]]
        for n in range(N):
            l[n]=l[n]*(1-h)+al*q[n]+D*(q[(n+1)%N]+q[n-1])+w*.5*(q[(n+1)%N]-q[n-1])-be*S
    return loss/T,g
def optimise(a):
    """20 starts (learned, truncated ideal, 18 random) of 60 steps; the best 5 run to convergence or 1000 steps."""
    seed,other,P,con=a; m,z,B,st=setup(seed,other,P,[con],'AI'); T=30; nn=ns(T); id,sc=st[nm(con),'I'][5:]; cap=1/P['gd']; cs,sn=np.cos(PHI),np.sin(PHI); rng=np.random.default_rng([seed,77]); D=[]
    for i in range(4):
        v_,dz,x=m.path(T); q=wrap(z[-1]+dz-dz[0]); D.append((m.nz(nn)@B[1].T,m.cmp(q)+m.nz(nn),x,q+B[2]))
    def L(c): o=[grad(B[0],id,c,sc,*d,cs,sn) for d in D]; return np.mean([y[0] for y in o]),np.mean([y[1] for y in o],0)
    S=[[c.copy(),0*c,0*c,[],(9,c)] for c in [st[nm(con),'A'][2].clip(0,cap),st[nm(con),'I'][2]]+[rng.uniform(0,cap,id.shape) for _ in range(18)]]
    def steps(s,n):
        for _ in range(n):
            f,g=L(s[0]); s[3].append(f); k=len(s[3])
            if f<s[4][0]: s[4]=(f,s[0].copy())
            gn=np.linalg.norm(g); g=g/max(1.,gn/1.) ; s[1]=.9*s[1]+.1*g; s[2]=.99*s[2]+.01*g*g
            s[0]=(s[0]-cap*.05/(1+k/150)*(s[1]/(1-.9**k))/(np.sqrt(s[2]/(1-.99**k))+1e-10)).clip(0,cap)
    for s in S: steps(s,60)
    S=sorted(S,key=lambda s:s[4][0])[:5]
    best=lambda s,n:min(s[3][:n])
    for s in S:
        while len(s[3])<1000 and not(len(s[3])>=260 and best(s,len(s[3]))>.99*best(s,len(s[3])-200)): steps(s,40)
    S=sorted(S,key=lambda s:s[4][0]); conv=[len(s[3])<1000 for s in S[:3]]
    E=[[] for _ in range(5)]
    for i in range(10):
        v_,dz,x=m.path(T); q=wrap(z[-1]+dz-dz[0]); n1,Q=m.nz(nn),m.cmp(q)+m.nz(nn)
        for j in range(3): E[j].append(err(sim4(B[0],B[1],id,S[j][4][1],sc,x,n1,Q,False,False,0.,1.)[0],q,B[2]))
        for j,g in((3,'I'),(4,'A')): s=st[nm(con),g]; E[j].append(err(run2(m,P,s,x,n1,Q)[0],q,s[3]))
    e=[float(np.mean(x)) for x in E]; return dict(seed=seed,con=nm(con),best=e[0],top3=e[:3],ideal=e[3],learned=e[4],converged=bool(all(conv) and max(e[:3])-min(e[:3])<2),steps=[len(s[3]) for s in S],loss=[s[4][0] for s in S])
if __name__=="__main__":
    mode=sys.argv[1]; f=lambda x:np.round(np.asarray(x,float),2).tolist()
    with Pool(4) as pool:
        if mode=='smoke':
            m=Model(1,D0,False); v,z,x=m.path(20); g,g2=m.vis(z)+m.nz(len(z)),m.cmp(z)+m.nz(len(z)); W=m.rng.uniform(0,.05,(32,32)); id=ids(1); ck=np.take_along_axis(W,id,1)
            a=m.go(m.r0,W,W,x,g,g2,True,True); b=sim4(m.r0,W,id,ck,1.,x,g,g2,True,True,D0['eta'],17.); print('K=32 equals verified simulator',abs(a[0]-b[0]).max(),abs(np.take_along_axis(a[2],id,1)-b[2]).max())
            i4=id[:,:4].copy(); c=W[:,:4].copy(); n=2000; ar=(g[:n]@W.T,g2[:n],x[:n],z[:n]+.7); cs,sn=np.cos(PHI),np.sin(PHI); l,G=grad(m.r0,i4,c,8.,*ar,cs,sn)
            for p in((0,0),(9,2),(20,3)):
                d=np.zeros_like(c); d[p]=1e-6; print('gradient check',G[p],(grad(m.r0,i4,c+d,8.,*ar,cs,sn)[0]-grad(m.r0,i4,c-d,8.,*ar,cs,sn)[0])/2e-6)
            t=time.time(); X=batch2(pool,np.arange(4)+70,D0,CON,1); print('4 models',round(time.time()-t,1),'s; finite',all(np.isfinite(y).all() for y in X.values())); judge2(X,100)
        elif mode=='time':
            t=time.time(); r=optimise((71,72,D0,(int(sys.argv[2]),sys.argv[3]))); print(round(time.time()-t,1),'s',r)
        elif mode=='main':
            from scipy.stats import wilcoxon
            X=batch2(pool,np.arange(int(sys.argv[2]))+8*10**6,D0,CON,10); np.savez('stage2_main.npz',**X); V,T,ci=judge2(X); print(V,{k:f(x) for k,x in ci.items()},'vis_B',X['vis_B'].mean().round(2))
            p=sorted((wilcoxon(X['raw32|dark_A'],X[nm(k)+'|dark_A']).pvalue,nm(k)) for k in CON[1:]); h={}; q=0
            for i,(a,k) in enumerate(p): q=max(q,min(1,a*(len(p)-i))); h[k]=q
            for k in CON: k=nm(k); print(f'{k:7s} S {T[k][0]:.2f}',f(T[k][1]),'dark A/C/I',[round(X[f'{k}|dark_{g}'].mean(),1) for g in'ACI'],'vis A',X[k+'|vis_A'].mean().round(1),'silent',X[k+'|silent'].mean(),'Holm p vs full',h.get(k))
        elif mode=='opt':
            X=np.load('stage2_main.npz'); T=judge2(X)[1]; need=[c for c in CON if c==(32,'raw') or T[nm(c)][1][0]<=.5]; print('conditions',need,flush=True); n=int(sys.argv[2]); res=[]
            J=[(8*10**6+i,8*10**6+(i+1)%100,D0,c) for c in need for i in range(n)]
            for r in pool.imap(optimise,J): res.append(r); json.dump(res,open('stage2_opt.json','w'))
            E=(X['raw32|dark_C'].mean(),X['raw32|dark_I'].mean()); rng=np.random.default_rng(3)
            for c in need:
                q=[r for r in res if r['con']==nm(c)]; ix=rng.integers(0,len(q),(10000,len(q))); g=lambda k:np.array([r[k] for r in q]); S=lambda x:(round((E[0]-x.mean())/(E[0]-E[1]),2),f(np.percentile((E[0]-x[ix].mean(1))/(E[0]-E[1]),[2.5,97.5])))
                print(nm(c),'converged',int(g('converged').sum()),'/',len(q),'error best/ideal/learned',[round(g(k).mean(),1) for k in('best','ideal','learned')],'S best',S(g('best')),'S learned',S(g('learned')))
        else:
            n,per=int(sys.argv[2]),int(sys.argv[3]); rng=np.random.default_rng(20261222); res=[]
            for j in range(n):
                P={k:x*rng.uniform(.75,1.25) for k,x in D0.items()}; X=batch2(pool,np.arange(per)+9*10**6+1000*j,P,CON,4); V,T,ci=judge2(X,2000); res.append(dict(P=P,V=V,S={k:x[0] for k,x in T.items()},hi={k:x[1].tolist() for k,x in T.items()},silent=float(X['raw32|silent'].mean()))); json.dump(res,open('stage2_robust.json','w'),default=float); print(j,flush=True)
            for h in('H1','H2','H3B','H4'): print(h,{q:sum(r['V'][h]==q for r in res) for q in('yes','no','unclear')})
            for v in('raw','comp'): print(v,{q:sum(r['V'][v][0]==q for r in res) for q in('yes','no','unclear')},'first failing K',{str(k):sum(r['V'][v][1]==k for r in res) for k in KS+[None]})
            for c in CON: print(nm(c),'median S',round(float(np.median([r['S'][nm(c)] for r in res])),2),'sets with S>.5',sum(r['S'][nm(c)]>.5 for r in res))
