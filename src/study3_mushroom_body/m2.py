# SPDX-License-Identifier: GPL-3.0-or-later
"""M2：先知接法与随机接法的门槛测试。判定标准：docs/04_study3_mushroom_body.md、provenance/preregistered_criteria.md
接法: swap 随机；oracle 先知；raw 先知，只看均值差；kc / wire 只用先知选的 KC / 换法和通道；
      match 占比同先知，KC 和通道随机；info 占比同随机，按标签挑连接。
用法: m2.py select 0 40 | peaks | main 0 100 | robust 0 50"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys, json, time, numpy as np
from multiprocessing import Pool
from m1 import N, LR, P0, EDGE, stim, mat, calib, resp, train, test, oracle, params
X=2.**np.arange(11); FS=(.03,.08)
KINDS=('swap','oracle','raw','match','info','kc','wire')
GRID=['粗','粗_直接','旧','旧_直接','细','细_直接','细_边界','迁移','迁移_边界','新背景']
SCAL=['旧_未训练','活动比例','人工权重','爪数','人工占比','替换前活动','弱通道比例','中间通道比例','与先知同KC']
CONDS=[('swap',0.)]+[(k,f) for f in FS for k in KINDS]

def scores(I,V,W,cal,Z,lab):
    """每个（KC，爪，通道）换线后的区分度，保留全部候选。"""
    g,t,a=cal; A=W@Z; B0=A-a*A.sum(0)-t[:,None]/np.float32(g); S=np.full((N,I.shape[1],4),-1.)
    for c in range(I.shape[1]):
        q=np.where(I[:,c]<24)[0]
        if not len(q): continue
        rem=B0[q]-V[q,c,None]*Z[I[q,c]]
        for h in range(4):
            Y=np.maximum(rem+V[q,c,None]*Z[24+h],0); S[q,c,h]=np.abs(Y[:,lab].mean(1)-Y[:,~lab].mean(1))/(np.sqrt((Y[:,lab].var(1)+Y[:,~lab].var(1))/2)+.05)
    return S

def one(job):
    seed,p,nets,conds,full=job; rng=np.random.default_rng(seed); D,L=stim(rng,p)
    # 与 M1 相同的随机数顺序
    n=np.rint(np.clip(rng.normal(p['claw'],p['clawsd'],N),2,11)).astype(int); act=np.arange(11)<n[:,None]
    I=np.where(act,rng.integers(0,24,(N,11)),28); V=np.where(act,np.exp(-.0507+p['wsd']*rng.standard_normal((N,11))),0).astype('f4')
    th0=np.clip(np.abs(rng.normal(10,10*5.6/21.5*p['kcsd'],N)),.01,70).astype('f4'); w0=rng.random((N,2))
    perm=rng.permutation(N); cl=(rng.random(N)*n).astype(int); ch=rng.integers(0,4,N); W=mat(I,V); tot=V.sum(1); share=V/tot[:,None]
    Xc=np.concatenate([D['otr'].reshape(28,100,15)[...,:6].reshape(28,-1),D['ctr'],D['ftr']],1); out=[]; pre=[]
    sums=lambda Y,lb:np.stack([Y[:,~lb].sum(1),Y[:,lb].sum(1)],1)
    for net in nets:
        cal=calib(net,W,D['otr'],th0,p); Y=resp(W,cal,D['otr']); r=p['lr']*10**LR[net]/Y.mean(); k=p['C']/Y.max(); ini=cal if net!='random' else None
        w=train(w0,Y,L['o'],r); pre.append(test(w,resp(W,cal,D['ote']),L['o'],k)); c0=calib(net,W,Xc,th0,p,ini); a0=(resp(W,c0,D['ctr'])>0).mean(1); O={}
        def orc(s):
            if s=='mean':
                if s not in O: O[s]=oracle(I,V,W,c0,D['ctr'],L['c'],s)
            elif s not in O:         # 与 m1.oracle 相同（chk.py）
                S=O['S']=scores(I,V,W,c0,D['ctr'],L['c']); z=S.reshape(N,-1); O[s]=(np.argsort(-z.max(1)),np.stack(divmod(z.argmax(1),4),1))
            return O[s]
        def curve(sm,Z,lb):
            u=np.stack([(lambda z:z[:,0]-z[:,1])(w*np.exp(-r*x*sm)) for x in X]).astype('f4'); d=(u@Z)*np.where(lb,1,-1)
            return 1/(1+np.exp(np.clip(-k*d,-500,500))),d>0
        for kind,f in conds:
            m=round(f*N); q=perm[:m]; c,h=cl[q],ch[q]
            if kind in('oracle','raw'): o,ar=orc('dprime' if kind=='oracle' else 'mean'); q=o[:m]; c,h=ar[q,0],ar[q,1]
            elif kind=='kc': q=orc('dprime')[0][:m]; c,h=cl[q],ch[q]
            elif kind=='wire': ar=orc('dprime')[1]; c,h=ar[q,0],ar[q,1]
            elif kind=='match':     # 占比逐条匹配先知接法
                o,ar=orc('dprime'); t=share[o[:m],ar[o[:m],0]]; r2=np.random.default_rng(seed+7_000_000); used=np.zeros(N,bool); q=np.zeros(m,int); c=np.zeros(m,int)
                for j in np.argsort(-t):
                    g=r2.permutation(np.where(~used)[0])[:200]; e=np.where(act[g],np.abs(share[g]-t[j]),9.); a=np.unravel_index(e.argmin(),e.shape); q[j],c[j]=g[a[0]],a[1]; used[q[j]]=True
                h=r2.integers(0,4,m)
            elif kind=='info':      # 占比最接近的 200 个候选中取区分度最高的
                orc('dprime'); S=O['S']; bs,bh=S.max(2),S.argmax(2); t=share[q,c]; used=np.zeros(N,bool); q=np.zeros(m,int); c=np.zeros(m,int); r2=np.random.default_rng(seed+8_000_000)
                for j in r2.permutation(m):
                    e=np.where(act&~used[:,None],np.abs(share-t[j]),9.).ravel(); z=np.argpartition(e,200)[:200]; b=z[bs.ravel()[z].argmax()]; q[j],c[j]=divmod(b,11); used[q[j]]=True
                h=bh[q,c]
            J=I.copy(); J[q,c]=24+h; W2=mat(J,V); c2=calib(net,W2,Xc,th0,p,ini)
            sm=sums(resp(W2,c2,D['ctr']),L['c']); Ye=resp(W2,c2,D['cte']); Yo=resp(W2,c2,D['ote']); G=np.full((len(GRID),len(X)),np.nan)
            a,b=curve(sm,Ye,L['c']); G[0],G[1]=a.mean(1),b.mean(1); a,b=curve(sm,Yo,L['o']); G[2],G[3]=a.mean(1),b.mean(1)
            if full:
                Yf=resp(W2,c2,D['fte']); a,b=curve(sums(resp(W2,c2,D['ftr']),L['f']),Yf,L['f']); G[4],G[5],G[6]=a.mean(1),b.mean(1),a[:,EDGE].mean(1)
                a,_=curve(sm,Yf,L['f']); G[7],G[8]=a.mean(1),a[:,EDGE].mean(1); G[9]=curve(sm,resp(W2,c2,D['cnew']),L['c'])[0].mean(1)
            H=[test(w,Yo,L['o'],k),(Ye>0).mean()]+([V[q,c].mean(),n[q].mean(),share[q,c].mean(),a0[q].mean(),(h<2).mean(),np.isin(h,(1,2)).mean(),np.isin(q,orc('dprime')[0][:m]).mean()] if m else [np.nan]*7)
            out.append(np.concatenate([G.ravel(),H]))
    return np.array(out).reshape(len(nets),len(conds),-1),np.array(pre)

def run(seeds,p,nets,conds,full,pool):
    r=pool.map(one,[(s,p,nets,conds,full) for s in seeds],1); return np.array([x[0] for x in r]),np.array([x[1] for x in r])
NETS=('thomeo','random')
ROB=[(k,f) for f in FS for k in ('swap','oracle','match','info')]
if __name__=='__main__':
    t=time.time(); mode=sys.argv[1]
    if mode=='peaks':
        M=np.load('m2_select.npz')['R'].mean(0); nx=len(X)
        json.dump({f'{n}|{k}|{f}':{g:float(X[M[i,j,GRID.index(g)*nx:][:nx].argmax()]) for g in('粗','细')} for i,n in enumerate(NETS) for j,(k,f) in enumerate(CONDS)},open('peaks.json','w'),ensure_ascii=False,indent=0); sys.exit()
    a,b=map(int,sys.argv[2:4])
    with Pool(4) as pool:
        if mode in('select','main'):
            s0=32000 if mode=='select' else 50000; R,pre=run(range(s0+a,s0+b),P0,NETS,CONDS,True,pool); np.savez(f'm2_{mode}.npz',R=R,pre=pre)
        else:
            os.makedirs('rob',exist_ok=True)
            for i in range(a,b):
                if os.path.exists(f'rob/{i}.npz'): continue
                R,pre=run(range(2_000_000+1000*i,2_000_000+1000*i+60),params(i),NETS[:1],ROB,False,pool); np.savez(f'rob/{i}.npz',R=R,pre=pre,p=json.dumps(params(i))); print(i,round(time.time()-t),flush=True)
    print('秒',round(time.time()-t,1))
