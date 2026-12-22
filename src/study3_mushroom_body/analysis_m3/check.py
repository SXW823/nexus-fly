# SPDX-License-Identifier: GPL-3.0-or-later
"""核对重连规则的不变量。"""
from m3 import *
rng=np.random.default_rng(0); n=np.full(N,6); act=np.arange(11)<6; act=np.tile(act,(N,1)); I=np.where(act,rng.integers(0,24,(N,11)),28); V=np.where(act,rng.random((N,11)),0).astype('f4'); share=V/V.sum(1)[:,None]
CO=rng.random((28,N)); CO[:,:500]=0
for kind in('S0','S1','S2'):
    g=Wiring(I,rng.permutation(N)[:160],rng.integers(0,6,160),rng.integers(0,4,160)); r0=Wiring(I,g.q,g.c,g.h); mt=Matched(I,share,act,r0,np.random.default_rng(1))
    for d in range(9):
        old=CO[24+g.h,g.q]; i=update(kind,g,32,CO,rng); cur=Wiring(I,g.q,g.c,g.h); mt.step(i,cur)
        if kind!='S0': assert old[i].max()<=np.delete(old,i).min()+1e-6
        for w in(g,mt.w):
            A=(w.J>=24)&(w.J<28); assert A.sum()==160 and ((w.J<28)==act).all() and (w.J[w.q,w.c]==24+w.h).all() and len(set(zip(w.q,w.c)))==160
        a=np.bincount(g.q,minlength=N); b=np.bincount(mt.w.q,minlength=N); assert (np.sort(a)==np.sort(b)).all() and all(mt.w.q[j]==mt.phi[g.q[j]] for j in range(160))
        if kind=='S2': assert (CO[24+g.h[i],g.q[i]]>0).all()
print('不变量通过')
