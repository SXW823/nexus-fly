# SPDX-License-Identifier: GPL-3.0-or-later
"""M1：接入人工磁场强度信号，只调 KC 到输出的权重。设定和判定标准：docs/04_study3_mushroom_body.md、provenance/preregistered_criteria.md
接法: swap 随机替换一条气味连接；oracle 先知；frozen 接入后不重新校准；add 额外增加连接。
用法: m1.py main 0 100 | robust 0 50"""
import sys, os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json, time, numpy as np
from multiprocessing import Pool
import m0
N,M=m0.N,m0.M
FS=(0,.01,.03,.08,.15,.30); NBG=10; PREF=(np.arange(4)+.5)/4
P0=dict(kcsd=1.,A0=m0.A0,claw=6.,clawsd=1.7,wsd=.3527,noise=1.,peak=float(np.quantile(m0.HO,.95)),width=.15,cl1=.10,lr=1.,C=10.)
LR=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'m0_lr.json')))
X=2.**np.arange(8); FULL={'thomeo':16.,'random':8.}     # 训练量倍数；充分训练

GRID=['粗','粗_直接','旧','细','细_直接','细_边界','迁移','迁移_边界','旧_直接']; SCAL=['旧_未训练','活动比例','新背景','无背景','无背景活动比例','复习_粗','复习_旧','复习_旧_直接','旧_未训练_直接']

EDGE=np.broadcast_to(np.isin(np.arange(8),(3,4))[None,:,None],(NBG,8,4)).ravel()   # 细辨别中最靠近边界的两级

def noisy(rng,x,nt,p):
    sd=p['noise']*m0.BS[np.abs(x[...,None]-m0.BC).argmin(-1)]
    return np.maximum(x[...,None]+sd[...,None]*rng.standard_normal(x.shape+(nt,)),0)

def stim(rng,p):
    """返回 28 x 试次 的输入：旧气味 训练/测试，粗 训练/测试，细 训练/测试，及标签。"""
    x=np.zeros((M,100+NBG))
    for i in range(M):
        h,e=np.histogram(m0.HO[i],100); x[i]=rng.choice((e[:-1]+e[1:])/2,100+NBG,p=h/h.sum())
    od=noisy(rng,x[:,:100],30,p); s=5/od.max()
    z=lambda a:np.concatenate([a,np.zeros((4,)+a.shape[1:])]).reshape(28,-1)
    D={'otr':z(od[...,:15]),'ote':z(od[...,15:])}
    good=np.zeros(100,bool); good[rng.permutation(100)[:50]]=True; L={'o':np.repeat(good,15)}
    for t,u,n in (('c',np.array([.25,.75]),15),('f',(np.arange(8)+.5)/8,4)):
        fx=p['peak']*np.exp(-(u[None]-PREF[:,None])**2/2/p['width']**2)
        X=np.concatenate([np.repeat(x[:,100:,None],len(u),2),np.repeat(fx[:,None],NBG,1)])  # 28 x 背景 x 强度
        L[t]=np.broadcast_to((u>.5)[None,:,None],(NBG,len(u),n)).ravel()
        D[t+'tr']=noisy(rng,X,n,p).reshape(28,-1); D[t+'te']=noisy(rng,X,n,p).reshape(28,-1)
    y=np.zeros((M,NBG))                                                                    # 没见过的背景；没有背景
    for i in range(M):
        h,e=np.histogram(m0.HO[i],100); y[i]=rng.choice((e[:-1]+e[1:])/2,NBG,p=h/h.sum())
    u=np.array([.25,.75]); fx=np.repeat((p['peak']*np.exp(-(u[None]-PREF[:,None])**2/2/p['width']**2))[:,None],NBG,1)
    D['cnew']=noisy(rng,np.concatenate([np.repeat(y[...,None],2,2),fx]),15,p).reshape(28,-1)
    for k in ('ntr','nte'): D[k]=noisy(rng,np.concatenate([np.zeros((M,NBG,2)),fx]),15,p).reshape(28,-1)
    D={k:(v*s).astype('f4') for k,v in D.items()}; D['s']=s; D['xb']=x[:,100:]; return D,L

def mat(I,V):
    W=np.zeros((N,29),'f4'); np.add.at(W,(np.arange(N)[:,None],I),V); return W[:,:28]

def newton(B,t,A0):
    for _ in range(60):
        E=B-t[:,None]; on=E>0; m=(E*on).mean(1); n=on.mean(1); d=np.where(n>0,(m-A0)/np.maximum(n,1e-6),B.max(1)-t-A0)
        t=t+d
        if np.abs(d).max()<1e-3: break
    return t

def calib(net,W,X,th0,p,init=None):
    """稳态校准，返回 (g,t,a)：响应 = max(g*(A - a*S) - t, 0)。"""
    A=W@X; S=A.sum(0); c1=p['cl1']; c0=2*c1
    if net=='random':
        C=np.quantile(A/th0[:,None],1-c0); a=np.quantile((A-C*th0[:,None])/S,1-c1); return 1.,(C*th0).astype('f4'),np.float32(a)
    (g0,t,a)=init or (4.5,None,np.float32(7e-5)); lg=np.log(g0)
    def solve(lg,a,t):
        g=np.float32(np.exp(lg)); B=g*(A-a*S); t=newton(B,B.mean(1) if t is None else t,p['A0']); return t,(B>t[:,None]).mean(),(g*A>t[:,None]).mean()
    for _ in range(40):
        lo,hi=np.log(.05),np.log(200.); x=lg; step=.3; t,k1,k0=solve(x,a,t)   # g 越大，活动次数越少
        for _ in range(25):
            if abs(k1/c1-1)<.004: break
            if k1>c1: lo=x
            else: hi=x
            x2=x+np.clip(1.5*np.log(k1/c1),-1,1); x=x2 if lo<x2<hi else (lo+hi)/2
            t,k1,k0=solve(x,a,t)
        lg=x
        if abs(k0/k1-2)<.03: break
        a=np.float32(a*(2/(k0/k1)))
    else: raise RuntimeError(f'未收敛 {k1:.3f} {k0:.3f}')
    return float(np.exp(lg)),t,a

def resp(W,cal,X):
    g,t,a=cal; A=W@X; return np.maximum(np.float32(g)*(A-a*A.sum(0))-t[:,None],0)

def train(w,Y,lab,r):                 # w: N x 2（趋近、回避）；惩罚减弱趋近，奖励减弱回避
    return np.stack([w[:,0]*np.exp(-r*Y[:,~lab].sum(1)),w[:,1]*np.exp(-r*Y[:,lab].sum(1))],1)
def test(w,Y,lab,k):
    d=((w[:,0]-w[:,1]).astype('f4')@Y)*np.where(lab,1,-1); return (1/(1+np.exp(np.clip(-k*d,-500,500)))).mean()

def oracle(I,V,W,cal,X,lab,score):
    g,t,a=cal; A=W@X; B0=A-a*A.sum(0)-t[:,None]/np.float32(g); best=np.full(N,-1.); arg=np.zeros((N,2),int)
    for c in range(I.shape[1]):
        ok=I[:,c]<24
        if not ok.any(): continue
        rem=B0[ok]-V[ok,c,None]*X[I[ok,c]]
        for ch in range(4):
            Y=np.maximum(rem+V[ok,c,None]*X[24+ch],0); d=np.abs(Y[:,lab].mean(1)-Y[:,~lab].mean(1))
            if score=='dprime': d=d/(np.sqrt((Y[:,lab].var(1)+Y[:,~lab].var(1))/2)+.05)
            q=np.where(ok)[0]; m=d>best[q]; best[q[m]]=d[m]; arg[q[m]]=(c,ch)
    return np.argsort(-best),arg

def one(job):
    """conds: (网络, 接法, f)。返回 GRID x 训练量、SCAL（充分训练）和接入前的旧记忆。"""
    seed,p,conds,score=job; rng=np.random.default_rng(seed); D,L=stim(rng,p)
    n=np.rint(np.clip(rng.normal(p['claw'],p['clawsd'],N),2,11)).astype(int); act=np.arange(11)<n[:,None]
    I=np.where(act,rng.integers(0,24,(N,11)),28); V=np.where(act,np.exp(-.0507+p['wsd']*rng.standard_normal((N,11))),0).astype('f4')
    th0=np.clip(np.abs(rng.normal(10,10*5.6/21.5*p['kcsd'],N)),.01,70).astype('f4'); w0=rng.random((N,2))
    perm=rng.permutation(N); cl=(rng.random(N)*n).astype(int); ch=rng.integers(0,4,N); vadd=np.exp(-.0507+p['wsd']*rng.standard_normal(N)).astype('f4')
    Xc=np.concatenate([D['otr'].reshape(28,100,15)[...,:6].reshape(28,-1),D['ctr'],D['ftr']],1); W=mat(I,V); out=[]; pre={}
    for net in dict.fromkeys(c[0] for c in conds):
        cal=calib(net,W,D['otr'],th0,p); Y=resp(W,cal,D['otr']); r=p['lr']*10**LR[net if net=='random' else 'thomeo']/Y.mean(); k=p['C']/Y.max()
        ini=cal if net!='random' else None; w=train(w0,Y,L['o'],r); pre[net]=(w,r,k,test(w,resp(W,cal,D['ote']),L['o'],k)); orc={}
        for c in conds:
            if c[0]!=net: continue
            _,kind,f=c; m=round(f*N); J,U=I.copy(),V.copy()
            if kind=='oracle':
                if not orc:
                    c0=calib(net,W,Xc,th0,p,ini); orc['c']=oracle(I,V,W,c0,D['ctr'],L['c'],score); orc['f']=oracle(I,V,W,c0,D['ftr'],L['f'],score)
            G=np.full((len(GRID),len(X)),np.nan); H=np.full(len(SCAL),np.nan); hx=FULL[net]
            def curve(sm,Z,lb,sel=None,old=0):     # 各训练量下的正确率
                u=np.stack([(lambda z:z[:,0]-z[:,1])(w*np.exp(-r*(x*sm+old))) for x in np.atleast_1d(hx if sel=='full' else X)]).astype('f4')
                d=(u@Z)*np.where(lb,1,-1); a=1/(1+np.exp(np.clip(-k*d,-500,500))); return a,(d>0)
            sums=lambda Y,lb:np.stack([Y[:,~lb].sum(1),Y[:,lb].sum(1)],1)
            for tk,j in (('c',0),('f',1)):
                if kind=='oracle':
                    o,ar=orc[tk]; q=o[:m]; J=I.copy(); J[q,ar[q,0]]=24+ar[q,1]
                elif kind=='add':
                    q=perm[:m]; J=np.concatenate([I,np.full((N,1),28)],1); U=np.concatenate([V,np.zeros((N,1),'f4')],1); J[q,11]=24+ch[q]; U[q,11]=vadd[q]
                else: q=perm[:m]; J[q,cl[q]]=24+ch[q]
                if j==0 or kind=='oracle': W2=mat(J,U); cal2=cal if kind=='frozen' else calib(net,W2,Xc,th0,p,ini)
                sm=sums(resp(W2,cal2,D[tk+'tr']),L[tk]); Ye=resp(W2,cal2,D[tk+'te']); a,h=curve(sm,Ye,L[tk])
                if j==0:
                    Yo=resp(W2,cal2,D['ote']); Yf=resp(W2,cal2,D['fte']); G[0],G[1]=a.mean(1),h.mean(1); a,h=curve(sm,Yo,L['o']); G[2],G[8]=a.mean(1),h.mean(1)
                    a,_=curve(sm,Yf,L['f']); G[6],G[7]=a.mean(1),a[:,EDGE].mean(1); H[0]=test(w,Yo,L['o'],k); H[1]=(Ye>0).mean()
                    H[2]=curve(sm,resp(W2,cal2,D['cnew']),L['c'],'full')[0].mean(); Yn=resp(W2,cal2,D['nte']); H[4]=(Yn>0).mean()
                    H[3]=curve(sums(resp(W2,cal2,D['ntr']),L['c']),Yn,L['c'],'full')[0].mean()
                    so=sums(resp(W2,cal2,D['otr']),L['o'])*hx*300/1500; H[5]=curve(sm,Ye,L['c'],'full',old=so)[0].mean(); a,h=curve(sm,Yo,L['o'],'full',old=so); H[6],H[7]=a.mean(),h.mean(); H[8]=(((w[:,0]-w[:,1]).astype('f4')@Yo)*np.where(L['o'],1,-1)>0).mean()
                else: G[3],G[4],G[5]=a.mean(1),h.mean(1),a[:,EDGE].mean(1)
            res=np.concatenate([G.ravel(),H])
            out.append(res)
    return np.array(out),np.array([pre[c[0]][3] for c in conds])

def run(seeds,p,conds,score,pool): 
    r=pool.map(one,[(s,p,conds,score) for s in seeds],1); return np.array([x[0] for x in r]),np.array([x[1] for x in r])

def params(i):
    r=np.random.default_rng(777+i); return {k:v*r.uniform(.75,1.25) for k,v in P0.items()}
MAIN=[(n,k,f) for n in ('thomeo','random') for k,fs in (('swap',FS),('oracle',(.01,.08,.30)),('frozen',FS[1:]),('add',FS[1:] if n=='thomeo' else ())) for f in fs]
ROB=[('thomeo','swap',f) for f in (0,.01,.08,.30)]
if __name__=='__main__':
    t=time.time(); mode=sys.argv[1]; a,b=map(int,sys.argv[2:4])
    with Pool(4) as pool:
        if mode in('main','pilot'):
            R,pre=run(range((40000 if mode=='main' else 30000)+a,(40000 if mode=='main' else 30000)+b),P0,MAIN,'dprime',pool); np.savez(f'm1_{mode}.npz',R=R,pre=pre,conds=np.array(MAIN))
        else:
            for i in range(a,b):
                if os.path.exists(f'rob/{i}.npz'): continue
                R,pre=run(range(1_000_000+1000*i,1_000_000+1000*i+60),params(i),ROB,'dprime',pool); os.makedirs('rob',exist_ok=True); np.savez(f'rob/{i}.npz',R=R,pre=pre,p=json.dumps(params(i)))
                print(i,round(time.time()-t),flush=True)
    print('秒',round(time.time()-t,1))
