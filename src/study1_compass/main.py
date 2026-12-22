"""Study 1, Stage 1: groups A-I, hypotheses H1, H3, H4.
python main.py main 100 | robust 50 20 | enc 100 | smoke 2"""
import sys
from fast import *
from multiprocessing import Pool
D0=dict(eta=5e-5,gd=17.0,amp=2.0,base=0.45,sig=1.0,turn=8.0,width=0.8)
MULT=[0,1,2,5,10]; ROT=np.radians([-90,-60,-30,30,60,90]); PAIR=32.5; K=int(5/DT)
ns=lambda t:int(round(t/DT))

class Model:
    def __init__(s,seed,P,enc):
        s.P=P; s.rng=np.random.default_rng([seed,1]); ra=make_network(); s.r0=ra.r_init
        s.h=P['amp']*ra.determine_features_basic()[0]; s.base=P['base']*ra.r_init.sum()
        s.north=s.rng.uniform(-np.pi,np.pi); e=np.random.default_rng([seed,2])
        s.kap=np.log(.5)/(np.cos(P['width']/2)-1)
        s.pref=PHI.copy(); s.kc=np.full(32,s.kap)
        if enc: s.pref=e.uniform(-np.pi,np.pi,32); s.kc=np.log(.5)/(np.cos(P['width']*e.uniform(.5,1.5,32)/2)-1)
    def tun(s,z,pref,k): return s.h*(np.exp(k*(np.cos(pref[None]-z[:,None]-np.pi)+1))-1)/(np.exp(2*k)-1)
    def vis(s,z): return s.tun(z,PHI,s.kap)
    def cmp(s,z): return s.tun(z+s.north,s.pref,s.kc)
    def nz(s,n): return noise(n,s.base,s.rng)
    def path(s,T,still=False):
        v,z=truth(T,s.rng,s.P['turn'])
        if still: v=v*0; z=np.zeros_like(z)+z[0]
        return v,z,v+s.P['sig']*av_noise(T,s.rng)
    def go(s,r,W,W2,v,g1,g2,l1=False,l2=False,eta=None): return sim2(r,W,W2,v,g1,g2,l1,l2,eta=s.P['eta'] if eta is None else eta,gd=s.P['gd'])

def heading(seed,P): return truth(30+25+PAIR,np.random.default_rng([seed,3]),P['turn'])

def run(a):
    seed,other,P,enc,groups,rep,full=a; m=Model(seed,P,enc)
    b=np.cumsum([ns(30),ns(25),ns(PAIR)]); n=b[-1]; v,z=heading(seed,P); zo=heading(other,P)[1]
    vv=v+P['sig']*av_noise(n*DT,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]
    N1,N2=m.nz(n),m.nz(n); O=np.zeros((n,32)); Z=np.zeros((32,32))
    g1=m.vis(z); g1[:b[0]]=0; g1+=N1; pre=slice(0,b[1]); pa=slice(b[1],n)
    def fin(R,A,C): d=wrap(popvec(R[-K:])-z[-K:]); return (R[-1],A,C,circ_mean(d))
    st={}
    # compass present without a direction signal (absent in B)
    R,A0,C0=m.go(m.r0,W0[0],W0[1],vv[pre],g1[pre],N2[pre],True,True); r1=R[-1]
    Rb,Ab,_=m.go(m.r0,W0[0],Z,vv,g1,O,True,False); st['B']=fin(Rb,Ab,Z)
    true=m.cmp(z)[pa]; jump=np.repeat(m.rng.uniform(-np.pi,np.pi,7),ns(5))[:b[2]-b[1]]
    rnd=m.rng.uniform(0,1,true.shape); rnd*=true.sum(1).mean()/rnd.sum(1,keepdims=True)
    sig=dict(A=true,C=m.cmp(zo)[pa],D=m.cmp(z[pa]+jump),E=true,F=true,G=true,H=rnd)
    for g in groups:
        if g in'BI': continue
        w1,w2=A0,C0; x1=N1[pa] if g=='F' else g1[pa]; vp=vv[pa]; eta=None
        if g=='E': w2=W0[1]
        if g=='G': eta=P['eta']; # constant rate, see sim2c
        f=sim2c if g=='G' else None
        if f: R,A,C=f(r1,w1,w2,vp,x1,sig[g]+N2[pa],P['eta']*abs(vp).mean(),P['gd'])
        else: R,A,C=m.go(r1,w1,w2,vp,x1,sig[g]+N2[pa],True,g!='E')
        st[g]=fin(R,A,C)
    r,A,_,ref=st['B']; st['I']=(r,A,np.maximum(0,1-(m.cmp(PHI-ref)+m.base/32))/P['gd'],ref)
    out={}; T=30; nn=ns(T)
    def err(r,z0,ref): return np.degrees(abs(wrap(popvec(r)-z0-ref))).mean()
    def tests(which):
        for i in range(rep):
            v,dz,vv=m.path(T); z0=wrap(z[-1]+dz-dz[0]); n1,n2=m.nz(nn),m.nz(nn); V=m.vis(z0)+n1; M=m.cmp(z0)+n2
            for g,s in which.items():
                q=np.zeros_like(n2) if g=='B' else n2
                out.setdefault('dark_'+g,[]).append(err(m.go(s[0],s[1],s[2],vv,n1,np.zeros_like(n2) if g=='B' else M)[0],z0,s[3]))
                if not g.startswith('t'): out.setdefault('vis_'+g,[]).append(err(m.go(s[0],s[1],s[2],vv,V,q)[0],z0,s[3]))
    tests({g:st[g] for g in groups})
    sh={g:[] for g in groups if g!='B'}
    for q in ROT:
        v,dz,vv=m.path(T); z0=wrap(z[-1]+dz-dz[0]); zz=z0.copy(); zz[nn//2:]+=q; n1,M=m.nz(nn),m.cmp(zz)+m.nz(nn)
        for g in sh:
            s=st[g]; d=popvec(m.go(s[0],s[1],s[2],vv,n1,M)[0])-z0
            sh[g].append(wrap(circ_mean(d[-K:])-circ_mean(d[nn//2-K:nn//2])))
    for g in sh: out['gain_'+g]=[float(np.dot(ROT,sh[g])/np.dot(ROT,ROT))]; out['wrong_'+g]=[float(np.mean(np.sign(sh[g])!=np.sign(ROT)))]
    # H4: visual weights frozen; compass learns from baseline noise only
    s=st['A']; r,C=s[0],s[2]; zl=z[-1]; done=0; F={}
    for k in MULT[1:]:
        t=(k-done)*PAIR; v,dz,vv=m.path(t); z0=wrap(zl+dz-dz[0]); L=len(z0)
        R,_,C=m.go(r,s[1],C,vv,m.vis(z0)+m.nz(L),m.nz(L),False,True); r=R[-1]; zl=z0[-1]; done=k; F[f't{k}']=(s[0],s[1],C,s[3])
    if full:
        v,dz,vv=m.path(10*PAIR,still=True); z0=np.full(len(vv),z[-1]); L=len(z0)
        R,_,C=m.go(s[0],s[1],s[2],vv,m.vis(z0)+m.nz(L),m.nz(L),False,True); F['tstill']=(s[0],s[1],C,s[3])
    tests(F)
    if full: # exploratory: 60 deg conflict; compass cut in the dark
        for f in(.25,.5,1.0):
            o=[]
            for q in(-np.pi/3,np.pi/3):
                v,dz,vv=m.path(T); z0=wrap(z[-1]+dz-dz[0]); R=m.go(s[0],s[1],s[2],vv,m.vis(z0)+m.nz(nn),f*m.cmp(z0+q)+m.nz(nn))[0]; o.append(wrap(circ_mean(popvec(R[-K:])-z0[-K:])-s[3])/q)
            out[f'conf_{f}']=[float(np.mean(o))]
        for i in range(rep):
            v,dz,vv=m.path(T); z0=wrap(z[-1]+dz-dz[0]); n1,n2=m.nz(nn),m.nz(nn)
            for g in'AB': s=st[g]; out.setdefault('cut_'+g,[]).append(err(m.go(s[0],s[1],s[2],vv,n1,n2 if g=='A' else n2*0)[0],z0,s[3]))
    return {k:float(np.mean(x)) for k,x in out.items()}

@njit(cache=True)
def _const(v,c): return np.full(v.shape,c)
def sim2c(r,W,W2,v,g1,g2,rate,gd):
    """Constant learning rate: same dynamics, but the plasticity gate does not see |v|."""
    return _sim2c(r,W,W2,v,g1,g2,rate,gd)
@njit(cache=True)
def _sim2c(r,W,W2,v,g1,g2,rate,gd,tau=0.05,al=-8.93,D=5.19,be=0.11,vr=3.64,dt=0.0025):
    T,N=g1.shape; r=r.copy(); W=W.copy(); W2=W2.copy(); R=np.zeros((T,N)); R[0]=r; q=np.zeros(N)
    for t in range(1,T):
        s=r.sum(); w=v[t]/vr
        for n in range(N):
            x=0.0
            for m in range(N): x+=W[n,m]*g1[t,m]+W2[n,m]*g2[t,m]
            a=r[n-1]; b=r[(n+1)%N]; u=al*r[n]+D*(a+b)-w*.5*(b-a)-be*s-x+1.0
            q[n]=r[n]+(-r[n]+max(u,0.0))*dt/tau
        r[:]=q; R[t]=r
        for n in range(N):
            k=rate*r[n]
            for m in range(N):
                W[n,m]=max(0.0,W[n,m]+k*(1-g1[t,m]-gd*W[n,m])); W2[n,m]=max(0.0,W2[n,m]+k*(1-g2[t,m]-gd*W2[n,m]))
    return R,W,W2

# ---------- analysis ----------
def verdict(X,B=10000):
    rng=np.random.default_rng(12345); n=len(X['dark_A']); ix=rng.integers(0,n,(B,n)); c=lambda q:np.percentile(q,[2.5,97.5])
    mu={k:np.asarray(x)[ix].mean(1) for k,x in X.items()}; pt={k:np.mean(x) for k,x in X.items()}
    S=lambda d,k:(d['dark_C']-d[k])/(d['dark_C']-d['dark_I']); out={}
    s,g=c(S(mu,'dark_A')),c(mu['gain_A'])
    out['H1']=('yes' if s[0]>.5 and g[0]>.8 else 'no' if s[1]<.5 or g[1]<.8 else 'unclear',S(pt,'dark_A'),s,pt['gain_A'],g)
    M=min(5,pt['vis_B']/2); v=[]; det=[]
    for r in'BH':
        q=c(mu['vis_A']-mu['vis_'+r]); det+=[pt['vis_A']-pt['vis_'+r],q]; v.append('yes' if q[1]<M else 'no' if q[0]>M else 'unclear')
    out['H3']=('yes' if v==['yes','yes'] else 'no' if 'no' in v else 'unclear',*det,M)
    dr=lambda d,k:S(d,'dark_A')-S(d,k); q=c(dr(mu,'dark_t10')); out['H4']=('yes' if q[0]>.2 else 'no' if q[1]<.2 else 'unclear',dr(pt,'dark_t10'),q)
    return out,pt,{k:c(x) for k,x in mu.items()},{k:(S(pt,k),c(S(mu,k))) for k in pt if k.startswith('dark_')}
def batch(pool,seeds,P,enc,groups,rep,full):
    L=pool.map(run,[(int(s),int(seeds[(i+1)%len(seeds)]),P,enc,groups,rep,full) for i,s in enumerate(seeds)],chunksize=1)
    return {k:np.array([x[k] for x in L]) for k in L[0]}
if __name__=="__main__":
    mode,n=sys.argv[1],int(sys.argv[2]); f=lambda x:np.round(np.asarray(x,float),2).tolist()
    with Pool(4) as pool:
        if mode=='smoke':
            X=batch(pool,np.arange(n)+5,D0,False,'ABCDEFGHI',2,True); verdict(X); print('ran; B vis, I dark only:',f(X['vis_B']),f(X['dark_I'])); print(all(np.isfinite(x).all() for x in X.values()))
        elif mode in('main','enc'):
            X=batch(pool,np.arange(n)+(10**6 if mode=='main' else 2*10**6),D0,mode=='enc','ABCDEFGHI' if mode=='main' else 'ABCHI',10,mode=='main')
            np.savez(mode+'.npz',**X); V,pt,ci,S=verdict(X)
            for k,x in V.items(): print(k,x[0],[f(y) for y in x[1:]])
            for k in pt: print(f'{k:12s}{pt[k]:8.2f}',f(ci[k]),'S',(f(S[k][0]),f(S[k][1])) if k in S else '')
            if mode=='main':
                from scipy.stats import wilcoxon
                p=sorted((wilcoxon(X['dark_A'],X['dark_'+g]).pvalue,g) for g in'DEFGH'); run_=0
                for i,(q,g) in enumerate(p): run_=max(run_,min(1,q*(5-i))); print('Holm A vs',g,run_)
        else:
            per=int(sys.argv[3]); rng=np.random.default_rng(777); import json; res=[]
            for j in range(n):
                P={k:x*rng.uniform(.75,1.25) for k,x in D0.items()}; X=batch(pool,np.arange(per)+3*10**6+1000*j,P,False,'ABCHI',4,False)
                V,pt,_,S=verdict(X,2000); res.append(dict(P=P,v={k:x[0] for k,x in V.items()},S=S['dark_A'][0],gain=pt['gain_A'],forget=V['H4'][1],h3=[V['H3'][1],V['H3'][3]],EC=pt['dark_C'],EI=pt['dark_I']))
                json.dump(res,open('robust.json','w'),default=float)
            for h in('H1','H3','H4'): print(h,{q:sum(r['v'][h]==q for r in res) for q in('yes','no','unclear')})
