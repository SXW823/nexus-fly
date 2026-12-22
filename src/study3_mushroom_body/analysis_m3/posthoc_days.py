# SPDX-License-Identifier: GPL-3.0-or-later
"""事后探索：更替天数加到 30 天，总训练量不变。"""
import m3; m3.DAYS=30
from analyse import *
if __name__=='__main__':
    with Pool(4) as pool: R=run(range(71000,71020),P0,NETS[:1],ROB,False,pool)[:,0]
    np.savez('posthoc_days.npz',R=R)
    for f in FS:
        G=lambda k,q:R[:,ROB.index((k,f)),GRID.index(q)*nx:][:,:nx]; v=lambda k,q='粗':cross(G(k,q),G(k,q)); s=lambda k,q:R[:,ROB.index((k,f)),len(GRID)*nx+SCAL.index(q)].mean()
        for k in('W','S0','S1','S2','M1','M2'): print(f,k,'粗',r3(v(k).mean()),'重训粗',r3(v(k,'重训粗').mean()),'KC总占比',r3(s(k,'KC总占比')),'旧未训练',r3(s(k,'旧_未训练')),'接收KC',r3(s(k,'接收KC数')))
        for k in('S1','S2'): d=v(k,'重训粗')-v('W','重训粗'); print('   重训',k,'-W',r3(d.mean()),r3(ci(d)))
