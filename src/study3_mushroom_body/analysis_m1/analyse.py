# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 判定。用法: analyse.py m1_main.npz | robust"""
import sys,json,numpy as np
from m1 import *
nx=len(X); LAB=lambda c:'能学会' if c[0]>.75 else '学不会' if c[1]<.75 else '无法判定'
def judge(R,conds,net,fs):
    n=len(R); ix=np.random.default_rng(1).integers(0,n,(5000,n)); ci=lambda v:np.quantile(v[ix].mean(1),[.025,.975]); I={c:i for i,c in enumerate(conds)}
    g=lambda k,f,m:R[:,I[net,k,f],GRID.index(m)*nx:][:,:nx]; h=lambda k,f,m:R[:,I[net,k,f],len(GRID)*nx+SCAL.index(m)]
    j=int(np.where(X==FULL[net])[0][0]); f0=g('swap',0,'粗')[:,j].mean(); ok=abs(f0-.5)<.02; res={}
    for f in fs:
        A=g('swap',f,'粗'); m=A.mean(0); pk=int(m.argmax()); ok&=0<pk<nx-1 and m[pk]-m[j]<.02; c=ci(A[:,j])
        st=h('swap',0,'旧_未训练')-h('swap',f,'旧_未训练'); to=g('swap',0,'旧')[:,j]-g('swap',f,'旧')[:,j]
        res[f]=dict(lab=LAB(c),acc=m[j],ci=c,peak=X[pk],pkacc=m[pk],struct=(st.mean(),ci(st)),total=(to.mean(),ci(to)),acc1=m[0])
    res['f0']=f0; res['前提']=bool(ok); res['H1']=bool(ok and res[.01]['lab']=='学不会' and res[.3]['lab']=='能学会'); return res,g,h,ci,j,I
if __name__=='__main__':
    r3=lambda v:np.round(v,3)
    if sys.argv[1]!='robust':
        z=np.load(sys.argv[1]); R=z['R']; conds=[(str(a),str(b),float(c)) for a,b,c in z['conds']]
        for net in('thomeo','random'):
            res,g,h,ci,j,I=judge(R,conds,net,FS[1:]); print(f"\n=== {net} n={len(R)} 充分训练 x{X[j]:.0f}  f0 {res['f0']:.3f} 前提 {res['前提']} 假设1 {res['H1']}")
            p0=z['pre'][:,I[net,'swap',0]]; u=h('swap',0,'旧_未训练'); a=g('swap',0,'旧')
            print('旧记忆: 接入前',r3(p0.mean()),'| f0 校准后未训练',r3(u.mean()),'| f0 x1',r3(a[:,0].mean()),'| f0 充分训练',r3(a[:,j].mean()),'遗忘',r3((u-a[:,j]).mean()),r3(ci(u-a[:,j])))
            b=g('swap',0,'旧_直接'); print('旧记忆直接判定: f0 未训练',r3(h('swap',0,'旧_未训练_直接').mean()),'各训练量',r3(b.mean(0)),'f=0.3',r3(g('swap',.3,'旧_直接').mean(0)),'| 复习后 f0',r3(h('swap',0,'复习_旧_直接').mean()))
            print('粗 直接判定（充分）区间',{f:r3(ci(g('swap',f,'粗_直接')[:,j])).tolist() for f in FS[1:]})
            for f in FS[1:]:
                v=res[f]; print(f"f={f:<4} 准确率 x1 {v['acc1']:.3f} 充分 {v['acc']:.3f} {r3(v['ci'])} ΔAcc {v['acc']-res['f0']:+.3f} {v['lab']} 直接 {g('swap',f,'粗_直接')[:,j].mean():.3f} 峰值 x{v['peak']:.0f} {v['pkacc']:.3f} | 旧 {g('swap',f,'旧')[:,j].mean():.3f} 结构损失 {v['struct'][0]:+.4f} {np.round(v['struct'][1],4)} 总损失 {v['total'][0]:+.4f} {np.round(v['total'][1],4)}")
            print('曲线（粗 / 旧）'); [print(' ',k,f,r3(g(k,f,'粗').mean(0)),r3(g(k,f,'旧').mean(0))) for (q,k,f) in I if q==net]
            print('细 / 细直接 / 细边界 / 迁移 / 迁移边界 / 新背景 / 无背景 / 无背景活动 / 活动 / 复习粗 / 复习旧（充分训练）')
            for (q,k,f) in I:
                if q==net: print(' ',k,f,r3([g(k,f,m)[:,j].mean() for m in GRID[3:8]]),r3([h(k,f,m).mean() for m in SCAL[2:5]+[SCAL[1]]+SCAL[5:7]]),'细峰值 x',X[g(k,f,'细').mean(0).argmax()])
            print('先知/不重新校准/额外增加 减 随机替换（粗，充分）'); [print(' ',k,f,r3((g(k,f,'粗')-g('swap',f,'粗'))[:,j].mean()),r3(ci((g(k,f,'粗')-g('swap',f,'粗'))[:,j])),'旧',r3((g(k,f,'旧')-g('swap',f,'旧'))[:,j].mean()),r3(ci((g(k,f,'旧')-g('swap',f,'旧'))[:,j]))) for (q,k,f) in I if q==net and k!='swap']
            ix=np.random.default_rng(2).integers(0,len(R),(20000,len(R))); p=np.array([(g('swap',f,'细')[:,j][ix].mean(1)<=.75).mean() for f in FS[1:]]); o=np.argsort(p); q=np.zeros(5); q[o]=np.maximum.accumulate(np.minimum(p[o]*np.arange(5,0,-1),1)); print('细辨别能学会 Holm p',dict(zip(FS[1:],q.round(4).tolist())))
    else:
        S=[]
        for i in range(50): z=np.load(f'rob/{i}.npz'); S.append((judge(z['R'],ROB,'thomeo',(.01,.08,.3))[0],json.loads(str(z['p']))))
        print('组数',len(S),'前提',sum(s['前提'] for s,_ in S),'假设1成立',sum(s['H1'] for s,_ in S))
        for f in(.01,.08,.3):
            v=[s[f] for s,_ in S]; a=[x['acc'] for x in v]; print(f,{k:sum(x['lab']==k for x in v) for k in('能学会','学不会','无法判定')},'准确率 中位/最小/最大',r3([np.median(a),min(a),max(a)]),'峰值处最大',r3(max(x['pkacc'] for x in v)),*[f"{nm} 上限<.03: {sum(x[t][1][1]<.03 for x in v)} 下限>.03: {sum(x[t][1][0]>.03 for x in v)}" for nm,t in(('结构损失','struct'),('总损失','total'))])
        for i,(s,p) in enumerate(S):
            if not s['H1']: print('不成立',i,'前提',s['前提'],r3(s['f0']),{f:(s[f]['lab'],round(float(s[f]['acc']),3),float(s[f]['peak']),round(float(s[f]['pkacc']),3)) for f in(.01,.08,.3)},{k:round(v/P0[k],2) for k,v in p.items()})
