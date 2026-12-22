# SPDX-License-Identifier: GPL-3.0-or-later
"""事后探索：更替后新接入与一直保留连接的 KC，输出权重减弱了多少。"""
from m3 import *
def f1(seed,f=.08,x=16):
    p=P0; rng=np.random.default_rng(seed); D,L=stim(rng,p)
    n=np.rint(np.clip(rng.normal(p['claw'],p['clawsd'],N),2,11)).astype(int); act=np.arange(11)<n[:,None]
    I=np.where(act,rng.integers(0,24,(N,11)),28); V=np.where(act,np.exp(-.0507+p['wsd']*rng.standard_normal((N,11))),0).astype('f4')
    th0=np.clip(np.abs(rng.normal(10,10*5.6/21.5,N)),.01,70).astype('f4'); w0=rng.random((N,2))
    perm=rng.permutation(N); cl=(rng.random(N)*n).astype(int); ch=rng.integers(0,4,N); W=mat(I,V); lab=L['c']; r9=np.random.default_rng([seed,9])
    Xc=np.concatenate([D['otr'].reshape(28,100,15)[...,:6].reshape(28,-1),D['ctr'],D['ftr']],1); days=[D['ctr']]+[daystim(r9,p,D) for _ in range(9)]
    cal=calib('thomeo',W,D['otr'],th0,p); Y=resp(W,cal,D['otr']); r=10**LR['thomeo']/Y.mean(); w=train(w0,Y,L['o'],r)
    m=round(f*N); g=Wiring(I,perm[:m],cl[perm[:m]],ch[perm[:m]]); rg=np.random.default_rng([seed,1]); born=np.zeros(m,int); sm=np.zeros((N,2)); c=cal
    for d in range(10):
        W2=mat(g.J,V); c=calib('thomeo',W2,Xc,th0,p,c); Yd=resp(W2,c,days[d]); sm+=np.stack([Yd[:,~lab].sum(1),Yd[:,lab].sum(1)],1)/10
        if d<9: born[update('S1',g,round(.2*m),days[d]@Yd.T/Yd.shape[1],rg)]=d+1
    ratio=(w*np.exp(-r*x*sm)).sum(1)/w.sum(1); ever=np.zeros(N,bool); ever[perm[:m]]=True; now=np.zeros(N,bool); now[g.q]=True
    # 两类试次造成的减弱之差
    sel=np.abs(sm[:,0]-sm[:,1])*r*x
    a=g.q[born==0]; b=g.q[born==9]; z=ever&~now
    return [ratio[a].mean(),ratio[b].mean(),ratio[z].mean(),sel[a].mean(),sel[b].mean(),sel[z].mean(),V[g.q,g.c][born==0].mean(),V[g.q,g.c][born==9].mean()]
if __name__=='__main__':
    with Pool(4) as P: R=np.array(P.map(f1,range(72000,72020)))
    for n,a,s in zip(['剩余权重 一直保留','剩余权重 最后一晚新接','剩余权重 已失去连接','强弱选择性 一直保留','强弱选择性 最后一晚新接','强弱选择性 已失去连接','输入权重 一直保留','输入权重 最后一晚新接'],R.mean(0),R.std(0)/20**.5): print(n,round(a,3),'±',round(s,3))
