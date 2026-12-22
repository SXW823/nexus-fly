# SPDX-License-Identifier: GPL-3.0-or-later
"""M3 判定（标准见 PLAN.md）。用法: analyse.py main | robust | sens"""
import sys,json,numpy as np
from m3 import *
nx=len(X); r3=lambda v:np.round(np.asarray(v,float),3).tolist(); Q=[.00625,.99375]
def ci(d): ix=np.random.default_rng(1).integers(0,len(d),(20000,len(d))); return np.quantile(d[ix].mean(1),Q)
def useful(s0,w): return '有用' if s0[0]>0 and w[0]>.05 else '没有用' if s0[1]<0 or w[1]<.05 else '无法判定'
def sign(c): return '高' if c[0]>0 else '低' if c[1]<0 else '无法判定'
def cross(G,Gp):                             # 两折交叉：G 指标，Gp 选峰值的指标
    A=np.arange(len(G))%2==0; o=np.zeros(len(G))
    for h in(A,~A): o[~h]=G[~h][:,Gp[h].mean(0).argmax()]
    return o
def verdicts(v,f):
    o={}
    for s in('S1','S2'):
        c={n:(v(s,f)-v(b,f)) for n,b in(('S0','S0'),('W','W'),('匹配','M'+s[1]))}; k={n:ci(d) for n,d in c.items()}; old=v('W',f,'旧')-v(s,f,'旧'); ko=ci(old); q=v(s,f,'重训粗')-v('W',f,'重训粗'); t=v(s,f)-v(s,f,'重训粗')
        o[s]=dict(d={n:float(d.mean()) for n,d in c.items()},k={n:r3(x) for n,x in k.items()},有用=useful(k['S0'],k['W']),比W差=bool(k['W'][1]<0),不只是强度=sign(k['匹配']),占比可解释=bool(k['匹配'][0]>-.05 and k['匹配'][1]<.05),旧损失=float(old.mean()),旧ci=np.round(ko,4).tolist(),旧无损=bool(ko[1]<.03),接线质量=float(q.mean()),质量ci=r3(ci(q)),更替代价=float(t.mean()),代价ci=r3(ci(t)))
    d=v('S2',f)-v('S1',f); o['S2-S1']=dict(d=float(d.mean()),k=r3(ci(d)),判定=sign(ci(d))); return o
def show(o):
    for a,b in o.items(): print('   ',a,json.dumps(b,ensure_ascii=False))
if __name__=='__main__' and sys.argv[1]=='main':
    R=np.load(sys.argv[2] if len(sys.argv)>2 else 'm3_main.npz')['R']; P=json.load(open('peaks.json')); print('n',len(R),'nan',int(np.isnan(R[:,:,1:,:len(GRID)*nx]).sum()))
    for a,net in enumerate(NETS):
        g=lambda k,f,m:R[:,a,MAINC.index((k,f)),GRID.index(m)*nx:][:,:nx]; s=lambda k,f,m:R[:,a,MAINC.index((k,f)),len(GRID)*nx+SCAL.index(m)]
        def v(k,f,m='粗'):
            t='细' if m in('细','细_直接','细_边界') else '重训粗' if m[:2]=='重训' else '粗'; return g(k,f,m)[:,int(np.log2(P[f'{net}|{k}|{f}'][t]))]
        f0=g('W',0.,'粗').mean(0); print(f'\n=== {net} f0 {r3([f0.min(),f0.max()])} 前提 f0:',bool(np.abs(f0-.5).max()<.02))
        for f in FS:
            bad=[(k,P[f'{net}|{k}|{f}']['粗']) for k in('W','S0','S1','S2','M1','M2') if not 1<P[f'{net}|{k}|{f}']['粗']<1024 or g(k,f,'粗').mean(0).max()-v(k,f).mean()>=.02]
            print(f'-- {f:.0%} 峰值前提不满足: {bad}；占比匹配误差',[round(float(s(k,f,"占比误差").mean()),4) for k in('M1','M2')])
            for k in KINDS:
                print(f"  {k:6} x{P[f'{net}|{k}|{f}']['粗']:.0f} 粗 {v(k,f).mean():.3f} {r3(ci(v(k,f)))} 直接 {v(k,f,'粗_直接').mean():.3f} x16 {g(k,f,'粗')[:,4].mean():.3f} 重训粗 {v(k,f,'重训粗').mean():.3f} | 旧 {v(k,f,'旧').mean():.3f} x16 {g(k,f,'旧')[:,4].mean():.3f} 未训练 {s(k,f,'旧_未训练').mean():.3f} | 细 {v(k,f,'细').mean():.3f} 边界 {v(k,f,'细_边界').mean():.3f} 迁移 {v(k,f,'迁移').mean():.3f} 新背景 {v(k,f,'新背景').mean():.3f}")
                print('         '+' '.join(f'{q} {np.nanmean(s(k,f,q)):.3f}' for q in SCAL[1:] if not np.isnan(s(k,f,q)).all()))
            show(verdicts(v,f))
            for m in('重训粗','细','细_边界','迁移','迁移_边界','粗_直接'): d=v('S2',f,m)-v('S1',f,m); print(f'    过度集中 S2-S1 {m} {d.mean():+.3f} {r3(ci(d))}')
            for x,y in(('oracle','W'),('boost','W'),('S0','W'),('S1f','S0f'),('S2f','S0f'),('S2f','S1f'),('S0f','W'),('S1f','W'),('S2f','W')): d=v(x,f)-v(y,f); e=v(x,f,'重训粗')-v(y,f,'重训粗'); print(f'    {x}-{y} {d.mean():+.3f} {r3(ci(d))} 重训 {e.mean():+.3f} {r3(ci(e))}')
            for x in('S0','S1','S2'): d=(g(x,f,'粗')-g('W',f,'粗'))[:,4]; e=(g('W',f,'旧')-g(x,f,'旧'))[:,4]; print(f'    同为 x16: {x}-W {d.mean():+.3f} {r3(ci(d))} 旧损失 {e.mean():+.4f} {np.round(ci(e),4).tolist()}')
elif __name__=='__main__':
    sens=sys.argv[1]=='sens'; T={}
    def mk(R,cs,suf=()):
        G=lambda k,f,m:R[:,cs.index((k,f)+(() if k=='W' else suf)),GRID.index(m)*nx:][:,:nx]
        return lambda k,f,m='粗':cross(G(k,f,m),G(k,f,m if m=='重训粗' else '粗'))
    if sens:
        R=np.load('m3_sens.npz')['R'][:,0]; cs=[('W',f) for f in FS]+SENS
        for f in FS:
            for r in(.05,.1,.4):
                v=mk(R,cs,(r,)); print(f'{f:.0%} 更替 {r:.0%}',{k:r3([v(k,f).mean(),v(k,f,"重训粗").mean()]) for k in('W','S0','S1','S2','M2')},'（粗、重训粗）')
                for x,y in(('S1','S0'),('S1','W'),('S2','S0'),('S2','W'),('S2','M2'),('S2','S1')): d=v(x,f)-v(y,f); print(f'   {x}-{y} {d.mean():+.3f} {r3(ci(d))}')
    else:
        for f in FS: T[f]=[]
        for i in range(50):
            R=np.load(f'rob/{i}.npz')['R'][:,0]
            for f in FS: v=mk(R,ROB); o=verdicts(v,f); o['acc']={k:float(v(k,f).mean()) for k in('W','S0','S1','S2','M1','M2')}; T[f].append(o)
        json.dump({str(f):T[f] for f in FS},open('robust.json','w'),ensure_ascii=False); q=lambda z:r3([np.median(z),min(z),max(z)])
        for f in FS:
            t=T[f]; print(f'== {f:.0%} 组数 {len(t)} 准确率 中位/最小/最大',{k:q([x['acc'][k] for x in t]) for k in t[0]['acc']})
            for s in('S1','S2'):
                z=[x[s] for x in t]; print(' ',s,{l:sum(x['有用']==l for x in z) for l in('有用','没有用','无法判定')},'比W差',sum(x['比W差'] for x in z),'高于S0',sum(x['k']['S0'][0]>0 for x in z),'不只是强度',{l:sum(x['不只是强度']==l for x in z) for l in('高','低','无法判定')},'占比可解释',sum(x['占比可解释'] for x in z),'旧无损',sum(x['旧无损'] for x in z),'接线质量>0',sum(x['质量ci'][0]>0 for x in z),'<0',sum(x['质量ci'][1]<0 for x in z),'更替代价<0',sum(x['代价ci'][1]<0 for x in z))
                for n in('S0','W','匹配'): print('     减',n,q([x['d'][n] for x in z]))
                print('     旧损失',q([x['旧损失'] for x in z]),'接线质量',q([x['接线质量'] for x in z]),'更替代价',q([x['更替代价'] for x in z]))
            print('  S2-S1',q([x['S2-S1']['d'] for x in t]),{l:sum(x['S2-S1']['判定']==l for x in t) for l in('高','低','无法判定')})
