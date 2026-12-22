# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 判定。用法: analyse.py main | robust"""
import sys,json,numpy as np
from m2 import *
nx=len(X); r3=lambda v:np.round(np.asarray(v,float),3)
def boot(n,seed=1): return np.random.default_rng(seed).integers(0,n,(20000,n))
def ci(d,ix): return np.quantile(d[ix].mean(1),[.0125,.9875])
gate=lambda c:'有改进空间' if c[0]>.05 else '提升不足' if c[1]<.05 else '无法判定'
def explain(c): return '/'.join(([] if c[0]<=0 else ['选择有额外好处'])+(['基本可由占比解释'] if c[0]>-.05 and c[1]<.05 else [])) or '无法判定'
if __name__=='__main__' and sys.argv[1]=='main':
    R=np.load('m2_main.npz')['R']; P=json.load(open('peaks.json')); ix=boot(len(R))
    for a,net in enumerate(NETS):
        g=lambda k,f,m:R[:,a,CONDS.index((k,f)),GRID.index(m)*nx:][:,:nx]; s=lambda k,f,m:R[:,a,CONDS.index((k,f)),len(GRID)*nx+SCAL.index(m)]
        pk=lambda k,f,t='粗':int(np.where(X==P[f'{net}|{k}|{f}'][t])[0][0]); v=lambda k,f,m='粗':g(k,f,m)[:,pk(k,f)]
        f0=g('swap',0.,'粗').mean(0); ok=np.abs(f0-.5).max()<.02
        for f in FS:
            for k in('swap','oracle'): j=pk(k,f); m=g(k,f,'粗').mean(0); ok&=0<j<nx-1 and m.max()-m[j]<.02
        print(f'\n=== {net} n={len(R)} 前提 {bool(ok)} f0 {r3([f0.min(),f0.max()])}')
        for f in FS:
            print(f'-- {f:.0%}')
            for k in KINDS:
                c=ci(v(k,f),ix); print(f"  {k:7} 峰值 x{X[pk(k,f)]:.0f} 准确率 {v(k,f).mean():.3f} {r3(c)} 直接 {v(k,f,'粗_直接').mean():.3f} x1 {g(k,f,'粗')[:,0].mean():.3f} x16 {g(k,f,'粗')[:,4].mean():.3f} | 旧 {v(k,f,'旧').mean():.3f} 未训练 {s(k,f,'旧_未训练').mean():.3f} | 细 x{X[pk(k,f,'细')]:.0f} {g(k,f,'细')[:,pk(k,f,'细')].mean():.3f} 边界 {g(k,f,'细_边界')[:,pk(k,f,'细')].mean():.3f} 迁移 {v(k,f,'迁移').mean():.3f} 新背景 {v(k,f,'新背景').mean():.3f} | "+' '.join(f'{q} {s(k,f,q).mean():.3f}' for q in SCAL[1:]))
            for nm,x,y in(('门槛 oracle-swap','oracle','swap'),('raw-swap','raw','swap'),('占比作用 match-swap','match','swap'),('选择作用 info-swap','info','swap'),('超出占比 oracle-match','oracle','match'),('kc-swap','kc','swap'),('wire-swap','wire','swap')):
                d=v(x,f)-v(y,f); c=ci(d,ix); print(f'  {nm}: {d.mean():+.3f} {r3(c)}',explain(c) if '超出' in nm else gate(c),'| 直接',r3((v(x,f,'粗_直接')-v(y,f,'粗_直接')).mean()),'| x1',r3((g(x,f,'粗')-g(y,f,'粗'))[:,0].mean()),'x16',r3((g(x,f,'粗')-g(y,f,'粗'))[:,4].mean()),r3(ci((g(x,f,'粗')-g(y,f,'粗'))[:,4],ix)))
            for k in('oracle','match'):
                for nm,d in(('各自峰值',v('swap',f,'旧')-v(k,f,'旧')),('未训练',s('swap',f,'旧_未训练')-s(k,f,'旧_未训练')),('同为 x16',(g('swap',f,'旧')-g(k,f,'旧'))[:,4])): c=ci(d,ix); print(f'  旧记忆额外损失 {k} {nm} {d.mean():+.4f}',np.round(c,4),'没有明显损失' if c[1]<.03 else '有损失' if c[0]>.03 else '无法判定')
elif __name__=='__main__':
    ix=boot(60); T={f:[] for f in FS}
    for i in range(50):
        R=np.load(f'rob/{i}.npz')['R'][:,0]; A=np.arange(60)%2==0
        def cf(k,f,m='粗',tr=None):
            G=lambda q:R[:,ROB.index((k,f)),GRID.index(q)*nx:][:,:nx]; o=np.zeros(60)
            for h in(A,~A): o[~h]=G(m)[~h][:,G('粗')[h].mean(0).argmax()]
            return o
        for f in FS:
            v={k:cf(k,f) for k in('swap','oracle','match','info')}; c=lambda x,y:((v[x]-v[y]).mean(),ci(v[x]-v[y],ix)); old=cf('swap',f,'旧')-cf('oracle',f,'旧')
            T[f].append(dict(acc={k:x.mean() for k,x in v.items()},D=c('oracle','swap'),M=c('match','swap'),I=c('info','swap'),E=c('oracle','match'),old=(old.mean(),ci(old,ix))))
    for f in FS:
        t=T[f]; q=lambda z:r3([np.median(z),min(z),max(z)]); print(f'== {f:.0%} 组数 {len(t)}'); print('  准确率 中位/最小/最大',{k:q([x['acc'][k] for x in t]).tolist() for k in t[0]['acc']})
        for nm,k in(('门槛 oracle-swap','D'),('占比 match-swap','M'),('选择 info-swap','I')): print(' ',nm,q([x[k][0] for x in t]),{l:sum(gate(x[k][1])==l for x in t) for l in('有改进空间','提升不足','无法判定')},'下限>0:',sum(x[k][1][0]>0 for x in t))
        e=[x['E'][1] for x in t]; print('  超出占比 oracle-match',q([x['E'][0] for x in t]),'下限>0:',sum(c[0]>0 for c in e),'±0.05 内:',sum(c[0]>-.05 and c[1]<.05 for c in e),'上限<0:',sum(c[1]<0 for c in e))
        print('  旧记忆额外损失',q([x['old'][0] for x in t]),'上限<0.03:',sum(x['old'][1][1]<.03 for x in t))
