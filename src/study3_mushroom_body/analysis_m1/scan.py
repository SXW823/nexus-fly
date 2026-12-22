# SPDX-License-Identifier: GPL-3.0-or-later
"""训练量扫描：a 学习率 x 倍；b 每轮新噪声，练 x 轮。"""
import sys,time,numpy as np
from m1 import *
FR=FS[1:]
def one(seed):
    p=P0; rng=np.random.default_rng(seed); D,L=stim(rng,p); r2=np.random.default_rng(seed+500_000)
    n=np.rint(np.clip(rng.normal(p['claw'],p['clawsd'],N),2,11)).astype(int); act=np.arange(11)<n[:,None]
    I=np.where(act,rng.integers(0,24,(N,11)),28); V=np.where(act,np.exp(-.0507+p['wsd']*rng.standard_normal((N,11))),0).astype('f4')
    th0=np.clip(np.abs(rng.normal(10,10*5.6/21.5,N)),.01,70).astype('f4'); w0=rng.random((N,2)); perm=rng.permutation(N); cl=(rng.random(N)*n).astype(int); ch=rng.integers(0,4,N)
    Xc=np.concatenate([D['otr'].reshape(28,100,15)[...,:6].reshape(28,-1),D['ctr'],D['ftr']],1); W=mat(I,V); out=np.zeros((2,len(FR),2,len(X),2))
    s=D['s']; xb=D['xb']; u=np.array([.25,.75]); fx=p['peak']*np.exp(-(u[None]-PREF[:,None])**2/2/p['width']**2); XM=np.concatenate([np.repeat(xb[...,None],2,2),np.repeat(fx[:,None],NBG,1)])
    fresh=[(noisy(r2,XM,15,p)*s).reshape(28,-1).astype('f4') for _ in range(int(X[-1]))]; lab=L['c']
    for a,net in enumerate(('thomeo','random')):
        cal=calib(net,W,D['otr'],th0,p); Y=resp(W,cal,D['otr']); r=p['lr']*10**LR[net]/Y.mean(); k=p['C']/Y.max(); w=train(w0,Y,L['o'],r)
        for b,f in enumerate(FR):
            q=perm[:round(f*N)]; J=I.copy(); J[q,cl[q]]=24+ch[q]; W2=mat(J,V); c2=calib(net,W2,Xc,th0,p); Ye,Yo=resp(W2,c2,D['cte']),resp(W2,c2,D['ote'])
            sm=lambda Z:np.stack([Z[:,~lab].sum(1),Z[:,lab].sum(1)],1); s0=sm(resp(W2,c2,D['ctr'])); cum=0
            for j,x in enumerate(X): w3=w*np.exp(-r*x*s0); out[a,b,0,j]=test(w3,Ye,lab,k),test(w3,Yo,L['o'],k)
            for z,F in enumerate(fresh):
                cum=cum+sm(resp(W2,c2,F))
                if z+1 in X: j=int(np.log2(z+1)); w3=w*np.exp(-r*cum); out[a,b,1,j]=test(w3,Ye,lab,k),test(w3,Yo,L['o'],k)
    return out
if __name__=='__main__':
    t=time.time()
    with Pool(4) as pool: R=np.array(pool.map(one,range(30000,30016),1))
    np.savez('scan.npz',R=R); m=R.mean(0)
    for a,net in enumerate(('thomeo','random')):
        for b,f in enumerate(FR):
            for c,nm in enumerate(('学习率','轮数')): print(net,f,nm,'新',m[a,b,c,:,0].round(3),'旧',m[a,b,c,:,1].round(3))
    print(round(time.time()-t))
