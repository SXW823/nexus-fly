# SPDX-License-Identifier: GPL-3.0-or-later
"""事后探索：门槛差值、占比与 11 个参数的秩相关。"""
import json,numpy as np
from scipy.stats import spearmanr
from m2 import *
nx=len(X)
for f in FS:
    D=[];E=[];S=[];PR=[];Q=[]
    for i in range(50):
        z=np.load(f'rob/{i}.npz'); R=z['R'][:,0]; p=json.loads(str(z['p'])); PR.append([p[k]/P0[k] for k in P0]); g=lambda k:R[:,ROB.index((k,f)),:nx].mean(0); s=lambda k,q:R[:,ROB.index((k,f)),len(GRID)*nx+SCAL.index(q)].mean()
        D.append(g('oracle').max()-g('swap').max()); E.append(g('match').max()-g('swap').max()); S.append(s('oracle','人工占比')-s('swap','人工占比')); Q.append(s('oracle','替换前活动'))
    PR=np.array(PR); D=np.array(D); print(f'{f:.0%} 与 oracle-swap 的秩相关',{k:round(spearmanr(PR[:,j],D)[0],2) for j,k in enumerate(P0)}); print('   占比差',round(spearmanr(S,D)[0],2),'占比差范围',np.round([min(S),np.median(S),max(S)],3))
    b=np.argsort(D)[:9]; print('   最低 9 组: D',np.round(D[b],3),'match-swap',np.round(np.array(E)[b],3),'占比差',np.round(np.array(S)[b],2),'先知所选 KC 原活动',np.round(np.array(Q)[b],2)); [print('    ',k,np.round(PR[b,j],2)) for j,k in enumerate(P0) if k in('kcsd','A0','claw','cl1','wsd')]
