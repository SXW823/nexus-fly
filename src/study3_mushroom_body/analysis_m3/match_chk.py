# SPDX-License-Identifier: GPL-3.0-or-later
"""核对占比匹配误差；标记值 9 表示接收 KC 数不一致。"""
import json
from analyse import *
R=np.load('m3_main.npz')['R'][:,0]; P=json.load(open('peaks.json')); nx=len(X)
for f in FS:
    for s,m in(('S1','M1'),('S2','M2')):
        z=lambda k,q:R[:,MAINC.index((k,f)),len(GRID)*nx+SCAL.index(q)]; v=lambda k,q='粗':R[:,MAINC.index((k,f)),GRID.index(q)*nx+int(np.log2(P[f'thomeo|{k}|{f}'][q]))]
        e=z(m,'占比误差'); ok=e<9; d=v(s)-v(m); t=v(s,'重训粗')-v(m,'重训粗')
        print(f,s,'标记模型数',(~ok).sum(),'其余误差均值/最大',r3([e[ok].mean(),e[ok].max()]),'KC数差(标记模型)',(z(s,'接收KC数')-z(m,'接收KC数'))[~ok],'KC总占比 规则/匹配',r3([z(s,'KC总占比').mean(),z(m,'KC总占比').mean()]),'连接占比',r3([z(s,'连接占比').mean(),z(m,'连接占比').mean()]),'差 全部',round(d.mean(),4),r3(ci(d)),'去掉后',round(d[ok].mean(),4),r3(ci(d[ok])),'重训差',round(t.mean(),4),r3(ci(t)))
