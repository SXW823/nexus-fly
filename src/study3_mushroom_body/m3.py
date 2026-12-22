# SPDX-License-Identifier: GPL-3.0-or-later
"""M3：输入到 KC 的重连规则。判定标准：analysis_m3/PLAN.md
用法: m3.py select 0 40 | peaks | main 0 100 | robust 0 50 | sens 0 40"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('NUMBA_NUM_THREADS','1')
import sys, json, time, numpy as np
from multiprocessing import Pool
import m0, m1, fastrob
m1.newton=fastrob.newton                    # numba 版
from m1 import N, LR, P0, EDGE, PREF, NBG, stim, noisy, calib, resp, train, test, oracle, params
X=2.**np.arange(11); FS=(.03,.08); DAYS=10; RATE=.2; NCAND=200
KINDS=('W','S0','S1','S2','M1','M2','boost','oracle','S0f','S1f','S2f')      # M1/M2：S1/S2 的占比匹配；f：不固定总数
GRID=['粗','粗_直接','旧','旧_直接','细','细_直接','细_边界','迁移','迁移_边界','新背景','重训粗','重训粗_直接']
SCAL=['旧_未训练','活动比例','未训练_粗','人工连接数','接收KC数','每KC连接数','每KC最多','连接占比','KC总占比','通道1','通道2','通道3','通道4','强弱兼收','通道偏斜','初始保留','占比误差','人工权重','粗试次活动']
MAINC=[('W',0.)]+[(k,f) for f in FS for k in KINDS]
ROB=[('W',0.)]+[(k,f) for f in FS for k in ('W','S0','S1','S2','M1','M2')]
SENS=[(k,f,r) for f in FS for r in (.05,.1,.4) for k in ('S0','S1','S2','M2')]
NETS=('thomeo','random')
IDX=np.arange(N)[:,None]

def mat(J,V): return np.bincount((IDX*29+J).ravel(),V.ravel(),N*29).reshape(N,29)[:,:28].astype('f4')

def daystim(rng,p,D):                       # 每“天”的粗辨别训练，新噪声
    u=np.array([.25,.75]); fx=p['peak']*np.exp(-(u[None]-PREF[:,None])**2/2/p['width']**2)
    Z=np.concatenate([np.repeat(D['xb'][:,:,None],2,2),np.repeat(fx[:,None],NBG,1)])
    return (noisy(rng,Z,15,p).reshape(28,-1)*D['s']).astype('f4')

class Wiring:
    """人工连接 i 位于 (q[i],c[i])，通道 h[i]；J 为每条爪的输入（24 起为人工，28 为空）。"""
    def __init__(s,I,q,c,h): s.J=I.copy(); s.q,s.c,s.h=q.copy(),c.copy(),h.copy(); s.J[q,c]=24+h
    def free(s,i,rng): s.J[s.q[i],s.c[i]]=rng.integers(0,24,len(i))
    def put(s,i,k,c,h): s.q[i],s.c[i],s.h[i]=k,c,h; s.J[k,c]=24+h

def update(kind,w,n,CO,rng):
    """一次夜间更替：剪 n 条人工连接，再在 n 个位置替换气味连接。CO: 28 x N 的共同活动。"""
    m=len(w.q); jit=rng.random(m)
    i=np.argsort(jit if kind=='S0' else CO[24+w.h,w.q]+1e-9*jit,kind='stable')[:n]
    odour=w.J<24                                                   # 刚空出的爪当晚不再使用
    w.free(i,rng); new=[]
    if kind=='S2':                                                  # 按共同活动抽取 (通道, KC)，不放回
        with np.errstate(divide='ignore'): g=np.log(CO[24:])+rng.gumbel(size=(4,N))
        order=np.argsort(-g.ravel())[:4*n+200]; cand=[(o//N,o%N) for o in order if np.isfinite(g.ravel()[o])]
    else: cand=list(zip(rng.integers(0,4,4*n+200),rng.integers(0,N,4*n+200)))
    for h,k in cand:
        if len(new)==n: break
        cs=np.where(odour[k])[0]
        if not len(cs): continue
        c=rng.choice(cs) if kind=='S0' else cs[(CO[w.J[k,cs],k]+1e-9*rng.random(len(cs))).argmin()]
        odour[k,c]=False; w.put(i[len(new)],k,c,h); new.append((k,c,h))
    assert len(new)==n
    return i

def update_free(kind,J,act,n,CO,rng):
    """不固定总数：在全部连接中剪 n 条，从 28 路输入补新。"""
    k,c=np.where(act); s=CO[J[k,c],k]+1e-9*rng.random(len(k)) if kind!='S0f' else rng.random(len(k)); i=np.argsort(s)[:n]
    if kind=='S2f':
        for a,b in zip(k[i],c[i]):
            pr=CO[:,a]; J[a,b]=rng.choice(28,p=pr/pr.sum()) if pr.sum()>0 else rng.integers(28)
    else: J[k[i],c[i]]=rng.integers(0,28,n)

class Matched:
    """占比匹配：与规则组逐条配对，KC 和通道随机，匹配每个 KC 的连接数和人工总占比。"""
    def __init__(s,I,share,act,ref,rng):
        s.share,s.act,s.rng=share,act,rng; m=len(ref.q); s.w=Wiring(I,np.zeros(0,int),np.zeros(0,int),np.zeros(0,int)); s.w.q=np.zeros(m,int); s.w.c=np.zeros(m,int); s.w.h=np.zeros(m,int); s.phi={}
        s.live=np.zeros(m,bool); s.add(np.argsort(-share[ref.q,ref.c]),ref)
    def add(s,idx,ref):
        for i in idx:
            A=ref.q[i]; od=s.w.J<24
            tgt=s.share[A,ref.c[(ref.q==A)&(s.live|(np.arange(len(ref.q))==i))]].sum()       # 目标占比
            if A in s.phi:
                B=s.phi[A]; have=s.share[B,s.w.c[s.live&(s.w.q==B)]].sum(); e=np.where(od[B],np.abs(have+s.share[B]-tgt),9.)
                if e.min()<9: s.w.put(i,B,e.argmin(),s.rng.integers(4)); s.live[i]=True; continue
            used=np.isin(np.arange(N),s.w.q[s.live]); g=s.rng.permutation(np.where(~used)[0])[:NCAND]; e=np.where(od[g],np.abs(s.share[g]-tgt),9.); a=np.unravel_index(e.argmin(),e.shape)
            s.phi[A]=g[a[0]]; s.w.put(i,g[a[0]],a[1],s.rng.integers(4)); s.live[i]=True
    def step(s,i,ref):
        s.w.free(i,s.rng); s.live[i]=False; keep=set(ref.q[s.live]); s.phi={A:B for A,B in s.phi.items() if A in keep}; s.add(i,ref)

def one(job):
    seed,p,nets,conds,full=job; rng=np.random.default_rng(seed); D,L=stim(rng,p)
    # 与 M1、M2 相同的随机数顺序
    n=np.rint(np.clip(rng.normal(p['claw'],p['clawsd'],N),2,11)).astype(int); act=np.arange(11)<n[:,None]
    I=np.where(act,rng.integers(0,24,(N,11)),28); V=np.where(act,np.exp(-.0507+p['wsd']*rng.standard_normal((N,11))),0).astype('f4')
    th0=np.clip(np.abs(rng.normal(10,10*5.6/21.5*p['kcsd'],N)),.01,70).astype('f4'); w0=rng.random((N,2))
    perm=rng.permutation(N); cl=(rng.random(N)*n).astype(int); ch=rng.integers(0,4,N); W=mat(I,V); tot=V.sum(1); share=V/tot[:,None]
    Xc=np.concatenate([D['otr'].reshape(28,100,15)[...,:6].reshape(28,-1),D['ctr'],D['ftr']],1); lab=L['c']; r9=np.random.default_rng([seed,9])
    days=[D['ctr']]+[daystim(r9,p,D) for _ in range(DAYS-1)]
    sums=lambda Y,lb:np.stack([Y[:,~lb].sum(1),Y[:,lb].sum(1)],1); out=[]
    for net in nets:
        cal=calib(net,W,D['otr'],th0,p); Y=resp(W,cal,D['otr']); r=p['lr']*10**LR[net]/Y.mean(); k=p['C']/Y.max(); ini=cal if net!='random' else None
        w=train(w0,Y,L['o'],r); hist={}
        def curve(sm,Z,lb):
            u=np.stack([(lambda z:z[:,0]-z[:,1])(w*np.exp(-r*x*sm)) for x in X]).astype('f4'); d=(u@Z)*np.where(lb,1,-1)
            return 1/(1+np.exp(np.clip(-k*d,-500,500))),d>0
        for cd in conds:
            kind,f=cd[:2]; rate=cd[2] if len(cd)>2 else RATE; m=round(f*N); nt=round(rate*m); q=perm[:m]; ref=None; err=np.nan
            rg=np.random.default_rng([seed,KINDS.index(kind),int(f*100),int(rate*100)])
            if kind=='oracle': c0=calib(net,W,Xc,th0,p,ini); o,ar=oracle(I,V,W,c0,D['ctr'],lab,'dprime'); g=Wiring(I,o[:m],ar[o[:m],0],ar[o[:m],1])
            else: g=Wiring(I,q,cl[q],ch[q])
            first=set(zip(g.q,g.c)) if m else set(); log=[]
            if kind in('M1','M2'): ref=hist['S'+kind[1],f,rate]; mt=Matched(I,share,act,ref[0][0],rg); g=mt.w
            sm=np.zeros((N,2)); c2=ini; static=kind in('W','oracle'); V2=V
            for d in range(DAYS):
                if d==0 or not static:
                    if kind=='boost':
                        s=np.empty(m); R=hist['S2',f,rate][d][0]; own=share[g.q,g.c]; s[np.argsort(own,kind='stable')]=np.sort(share[R.q,R.c])
                        V2=V.copy(); V2[g.q]*=((1-s)/(1-own))[:,None].astype('f4'); V2[g.q,g.c]=s*tot[g.q]      # 每个 KC 的总输入强度不变
                    W2=mat(g.J,V2); c2=calib(net,W2,Xc,th0,p,c2 if net!='random' else None)
                Yd=resp(W2,c2,days[d]); sm+=sums(Yd,lab)/DAYS
                if kind[0]=='S' and len(kind)==2: log.append([Wiring(I,g.q,g.c,g.h),None])
                if d==DAYS-1 or static: continue
                if kind in('S0','S1','S2'): log[-1][1]=update(kind,g,nt,days[d]@Yd.T/Yd.shape[1],rg)
                elif kind in('M1','M2'): mt.step(ref[d][1],ref[d+1][0])
                elif kind in('S0f','S1f','S2f'): update_free(kind,g.J,act,2*nt,days[d]@Yd.T/Yd.shape[1],rg)
            if log: hist[kind,f,rate]=log
            Ye=resp(W2,c2,D['cte']); Yo=resp(W2,c2,D['ote']); G=np.full((len(GRID),len(X)),np.nan)
            a,b=curve(sm,Ye,lab); G[0],G[1]=a.mean(1),b.mean(1); a,b=curve(sm,Yo,L['o']); G[2],G[3]=a.mean(1),b.mean(1)
            a,b=curve(sums(resp(W2,c2,D['ctr']),lab),Ye,lab); G[10],G[11]=a.mean(1),b.mean(1)    # 用最后的接线重新训练
            if full:
                Yf=resp(W2,c2,D['fte']); a,b=curve(sums(resp(W2,c2,D['ftr']),L['f']),Yf,L['f']); G[4],G[5],G[6]=a.mean(1),b.mean(1),a[:,EDGE].mean(1)
                a,_=curve(sm,Yf,L['f']); G[7],G[8]=a.mean(1),a[:,EDGE].mean(1); G[9]=curve(sm,resp(W2,c2,D['cnew']),lab)[0].mean(1)
            H=[test(w,Yo,L['o'],k),(Ye>0).mean(),test(w,Ye,lab,k)]
            A=(g.J>=24)&(g.J<28); na=A.sum()
            if na:
                kc,cc=np.where(A); hh=g.J[kc,cc]-24; cnt=A.sum(1); sh=(V2/tot[:,None]); per=(sh*A).sum(1); has=cnt>0; pc=np.bincount(hh,minlength=4)/na
                lo=np.zeros(N,bool); hi=np.zeros(N,bool); lo[kc[hh<2]]=True; hi[kc[hh>1]]=True
                if ref: R=ref[-1][0]; rp=np.zeros(N); np.add.at(rp,R.q,share[R.q,R.c]); err=np.abs(np.sort(rp[rp>0])-np.sort(per[has])).mean() if (rp>0).sum()==has.sum() else 9.
                H+=[na,has.sum(),cnt[has].mean(),cnt.max(),sh[kc,cc].mean(),per[has].mean(),*pc,(lo&hi).sum()/has.sum(),pc.max()-pc.min(),np.mean([z in first for z in zip(kc,cc)]),err,V2[kc,cc].mean(),(Ye>0)[has].mean()]
            else: H+=[0]+[np.nan]*15
            out.append(np.concatenate([G.ravel(),H]))
    return np.array(out).reshape(len(nets),len(conds),-1)

def run(seeds,p,nets,conds,full,pool): return np.array(pool.map(one,[(s,p,nets,conds,full) for s in seeds],1))
if __name__=='__main__':
    t=time.time(); mode=sys.argv[1]; nx=len(X)
    if mode=='peaks':
        M=np.load('m3_select.npz')['R'].mean(0)
        json.dump({f'{n}|{k}|{f}':{g:float(X[M[i,j,GRID.index(g)*nx:][:nx].argmax()]) for g in('粗','细','重训粗')} for i,n in enumerate(NETS) for j,(k,f) in enumerate(MAINC)},open('peaks.json','w'),ensure_ascii=False,indent=0); sys.exit()
    a,b=map(int,sys.argv[2:4])
    with Pool(4) as pool:
        if mode in('select','main'):
            s0=33000 if mode=='select' else 60000; np.savez(f'm3_{mode}.npz',R=run(range(s0+a,s0+b),P0,NETS,MAINC,True,pool))
        elif mode=='sens': np.savez('m3_sens.npz',R=run(range(70000+a,70000+b),P0,NETS[:1],[('W',f) for f in FS]+SENS,True,pool))
        else:
            os.makedirs('rob',exist_ok=True)
            for i in range(a,b):
                if os.path.exists(f'rob/{i}.npz'): continue
                R=run(range(3_000_000+1000*i,3_000_000+1000*i+60),params(i),NETS[:1],ROB,False,pool); np.savez(f'rob/{i}.npz',R=R,p=json.dumps(params(i))); print(i,round(time.time()-t),flush=True)
    print('秒',round(time.time()-t,1))
