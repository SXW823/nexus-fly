# SPDX-License-Identifier: GPL-3.0-or-later
"""M0：复现 Abdelrahman, Vasilaki & Lin 2021 (PNAS)。参数取自 aclinlab/CompensatoryVariability (GPLv3, commit 9f3f7e9)。
与原文不同：阈值和抑制用数值求根；每个模型用一组新气味。判定标准：provenance/preregistered_criteria.md
用法: m0.py pilot | main"""
import sys, os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np, scipy.io as sio
from multiprocessing import Pool
R=os.path.join(os.environ.get('COMPVAR_REPO',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','external','abdelrahman2021')),'')
HO=sio.loadmat(R+'Variability_degrades_Perf/hallem_olsen.mat')['hallem_olsen'][:110].T   # 24 x 110
BC=np.arange(10,311,20.)
BS=np.array([2.929936306,6.904458599,8.687898089,10.31847134,11.2611465,11.69426752,11.69426752,10.70063694,
             9.78343949,9.732484076,8.866242038,8.687898089,7.363057325,8.152866242,10.67515924,9.910828025]) # Bhandawat 2007
N,M,NOD,NT,NTR=2000,24,100,30,15
CL0,CL1,A0=.20,.10,.51
LRS=np.array([-5,-4,-3,-2.75,-2.5,-2.25,-2,-1,0,1.])
MODELS=['homog','random','whomeo','thomeo']

def odours(rng):
    x=np.zeros((M,NOD))
    for i in range(M):                       # 按直方图抽样
        h,e=np.histogram(HO[i],100); x[i]=rng.choice((e[:-1]+e[1:])/2,NOD,p=h/h.sum())
    sd=BS[np.abs(x[...,None]-BC).argmin(-1)]
    X=np.repeat(x[...,None],NT,2); X[...,1:]+=sd[...,None]*rng.standard_normal((M,NOD,NT-1))
    X=np.maximum(X,0); return 5*(X-X.min())/(X.max()-X.min())

def wiring(rng,claws,wfun):
    k=np.repeat(np.arange(N),claws); W=np.zeros((N,M))
    np.add.at(W,(k,rng.integers(0,M,k.size)),wfun(k.size)); return W

def sparsen(A,th):
    """缩放阈值和抑制，使无抑制时 20%、有抑制时 10% 活动。"""
    C=np.quantile(A/th,1-CL0); S=A.sum(0)
    return C*th, np.quantile((A-C*th)/S,1-CL1)

def level(B):
    """逐个 KC 求阈值 t，使 mean(max(B-t,0))=A0。"""
    s=-np.sort(-B,1); n=B.shape[1]; k=np.arange(1,n+1)
    t=(np.cumsum(s,1)-A0*n)/k; j=(s>t).sum(1)-1
    return t[np.arange(len(B)),j]

def thomeo(W0,X):
    """阈值版补偿：每个 KC 平均活动为 A0，并满足 20%/10%。"""
    A1=W0@X; S1=A1.sum(0); g,a=4.5,7e-5
    def solve(g,a):
        B=g*A1; t=level(B-a*g*S1); Y=B-a*g*S1>t[:,None]; return t,Y.mean(),(B>t[:,None]).mean()
    for _ in range(60):
        lo,hi=.2,60.                              # g 越大，活动次数越少
        for _ in range(18):
            g=np.sqrt(lo*hi); t,c1,c0=solve(g,a)
            if c1>CL1: lo=g
            else: hi=g
        if abs(c0/c1-2)<.02: break
        a*= (2/(c0/c1))**1.0
    return g*W0,t[:,None],a

def whomeo(rng,claws,X):
    """权重版补偿：同一 KC 的突触加同一个量，使平均活动为 A0。"""
    W0=wiring(rng,claws,lambda n:5+rng.random(n)); mask=W0>0
    th0=np.clip(np.abs(rng.normal(5,5*5.6/21.5,N)),.01,70)[:,None]
    P=mask@X; W=W0.copy(); C,a=10.,7e-5
    for it in range(1500):
        A=W@X; S=A.sum(0); Bn=A-C*th0; B=Bn-a*S; on=B>0
        m=np.maximum(B,0).mean(1); c1=on.mean(); c0=(Bn>0).mean()
        if np.abs(m-A0).max()<.02*A0 and abs(c1-CL1)<.002 and abs(c0/c1-2)<.04: break
        sl=np.maximum((on*P).mean(1),.02*P.mean(1))  # 对加量的斜率
        W=np.maximum(W-np.clip(.5*(m-A0)/sl,-2,2)[:,None]*mask,0)*(mask)
        C*=np.exp(np.clip(1.*(c1-CL1),-.05,.05)); a*=np.exp(np.clip(.1*(2-c0/c1),-.05,.05))
    else: raise RuntimeError(f'whomeo 未收敛 {np.abs(m-A0).max():.3f} {c1:.3f} {c0:.3f}')
    return W,C*th0,a

def learn(Y,good,W0,lrs,Cs=(10,1)):
    Y=Y.reshape(N,NOD,NT); Y=Y/Y.max(); T=Y[...,:NTR].sum(2); mu=Y[...,:NTR].mean(); out=np.zeros((len(lrs),len(Cs)))
    for i,l in enumerate(lrs):
        r=10**l/mu
        w1=W0[:,0]*np.exp(-r*T[:,~good].sum(1)); w2=W0[:,1]*np.exp(-r*T[:,good].sum(1))
        d=np.tensordot(w1-w2,Y[...,NTR:],1)*np.where(good,1,-1)[:,None]
        for j,c in enumerate(Cs): out[i,j]=(1/(1+np.exp(np.clip(-c*d,-500,500)))).mean()
    return out

def one(arg):
    seed,lrs=arg; rng=np.random.default_rng(seed)
    X3=odours(rng); Xa=X3.reshape(M,-1); Xt=X3[...,:NTR].reshape(M,-1)
    good=np.zeros(NOD,bool); good[rng.permutation(NOD)[:NOD//2]]=True
    claws=np.rint(np.clip(rng.normal(6,1.7,N),2,11)).astype(int); Wout=rng.random((N,2))
    nets={}
    W=wiring(rng,np.full(N,6),lambda n:np.ones(n)); nets['homog']=(W,*sparsen(W@Xt,np.ones((N,1))))
    Wr=wiring(rng,claws,lambda n:np.exp(-.0507+.3527*rng.standard_normal(n)))
    nets['random']=(Wr,*sparsen(Wr@Xt,np.clip(np.abs(rng.normal(10,10*5.6/21.5,N)),.01,70)[:,None]))
    nets['thomeo']=thomeo(Wr,Xt); nets['whomeo']=whomeo(rng,claws,Xt)
    acc,chk=[],[]
    for m in MODELS:
        W,th,a=nets[m]; A=W@Xa; Y=np.maximum(A-a*A.sum(0)-th,0); y=Y.reshape(N,NOD,NT)[...,:NTR].reshape(N,-1)
        At=W@Xt; chk.append(((y>0).mean(),(At>th).mean(),y.mean(1).std()/y.mean()))
        acc.append(learn(Y,good,Wout,LRS if lrs is None else [lrs[m]]))
    return np.array(acc),np.array(chk)

def ci(d,rng=np.random.default_rng(0)):
    b=d[rng.integers(0,len(d),(20000,len(d)))].mean(1); return f'{d.mean():+.3f} [{np.quantile(b,.025):+.3f}, {np.quantile(b,.975):+.3f}]'

if __name__=='__main__':
    mode=sys.argv[1]; import json
    if mode=='pilot':
        with Pool(4) as p: r=p.map(one,[(10_000+i,None) for i in range(10)],1)
        acc=np.array([x[0] for x in r]); chk=np.array([x[1] for x in r]).mean(0); best={}
        for i,m in enumerate(MODELS):
            a=acc[:,i,:,0].mean(0); best[m]=float(LRS[a.argmax()])
            print(m,'活动比例/无抑制/KC差异',chk[i].round(3),'各学习率',a.round(3),'选',best[m])
        json.dump(best,open('m0_lr.json','w'))
    else:
        lr=json.load(open('m0_lr.json'))
        with Pool(4) as p: r=p.map(one,[(20_000+i,lr) for i in range(50)],1)
        acc=np.array([x[0] for x in r])[:,:,0]; chk=np.array([x[1] for x in r]); np.savez('m0_main.npz',acc=acc,chk=chk,models=MODELS)
        for j,c in enumerate((10,1)):
            v={m:acc[:,i,j] for i,m in enumerate(MODELS)}
            print(f'C={c}',{m:(round(x.mean(),3),round(x.std(),3)) for m,x in v.items()})
            for a,b in (('homog','random'),('whomeo','random'),('thomeo','random'),('whomeo','homog'),('thomeo','homog')): print('  ',a,'-',b,ci(v[a]-v[b]))
        print('活动比例/无抑制/KC差异',dict(zip(MODELS,chk.mean(0).round(3).tolist())))
