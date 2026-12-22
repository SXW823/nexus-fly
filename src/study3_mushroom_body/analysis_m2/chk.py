# SPDX-License-Identifier: GPL-3.0-or-later
"""核对 m2.scores 与 m1.oracle 一致。"""
import numpy as np,m2,m1
rng=np.random.default_rng(5);I=rng.integers(0,24,(2000,11));V=rng.random((2000,11)).astype('f4');I[:,6:]=28;V[:,6:]=0
W=m1.mat(I,V);Z=rng.random((28,300)).astype('f4')*5;lab=rng.random(300)>.5;cal=(1.,np.full(2000,3.,'f4'),np.float32(1e-5))
S=m2.scores(I,V,W,cal,Z,lab);o,ar=m1.oracle(I,V,W,cal,Z,lab,'dprime');f=S.reshape(2000,-1)
print('一致',(np.stack(divmod(f.argmax(1),4),1)==ar).all(),np.abs(f.max(1)[o][:-1]>=f.max(1)[o][1:]).all())
