# SPDX-License-Identifier: GPL-3.0-or-later
"""用 numba 版 newton 运行 m2.py 的稳健性实验，其余不变。
用法: fastrob.py check | fastrob.py 0 50"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS','1')
import sys,time,json,numpy as np,numba as nb,m1,m2
@nb.njit(cache=True,fastmath={'reassoc','contract','nsz'})
def _step(B,t,A0,d):
    T=B.shape[1]; mx=0.
    for i in range(B.shape[0]):
        ti=t[i]; s=np.float32(0); n=np.int32(0); b=B[i]
        for j in range(T):
            e=b[j]-ti; on=e>0; s+=e if on else np.float32(0); n+=on
        d[i]=(s/T-A0)/(n/T) if n else b.max()-ti-A0
        mx=max(mx,abs(d[i]))
    return mx
slow=m1.newton
def newton(B,t,A0):
    B=np.ascontiguousarray(B); d=np.empty(len(t))
    t=np.array(t)
    for _ in range(60):
        mx=_step(B,t,A0,d); t=(t+d).astype(t.dtype)
        if mx<1e-3: break
    return t
if __name__=='__main__':
    if sys.argv[1]=='check':
        for i in (0,1,2):
            job=(31600+i,m2.params(i),m2.NETS[:1],m2.ROB,False); m1.newton=slow; t=time.time(); a,_=m2.one(job); t1=time.time(); m1.newton=newton; m2.one(job) if i==0 else 0; t2=time.time(); b,_=m2.one(job); print(i,'最大差',np.nanmax(np.abs(a-b)),'准确率最大差',np.nanmax(np.abs(a-b)[...,:11]),'慢/快 秒',round(t1-t,1),round(time.time()-t2,1),flush=True)
    else:
        m1.newton=newton; t=time.time(); os.makedirs('rob',exist_ok=True)
        with m2.Pool(4) as pool:
            for i in range(*map(int,sys.argv[1:3])):
                if os.path.exists(f'rob/{i}.npz'): continue
                R,pre=m2.run(range(2_000_000+1000*i,2_000_000+1000*i+60),m2.params(i),m2.NETS[:1],m2.ROB,False,pool); np.savez(f'rob/{i}.npz',R=R,pre=pre,p=json.dumps(m2.params(i))); print(i,round(time.time()-t),flush=True)
