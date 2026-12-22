"""Exploratory: does the second channel silence the ring in the first parameter set?"""
import json
from main import *
P=json.load(open('robust.json'))[0]['P']
for name,Q in(('default',D0),('set 1',P)):
    for ch in(1,2):
        o=[]
        for s in range(5):
            m=Model(5000+s,Q,False); n=ns(55); v,z=heading(5000+s,Q); vv=v[:n]+Q['sig']*av_noise(55,m.rng)
            W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]; g=m.vis(z[:n]); g[:ns(30)]=0
            R=m.go(m.r0,W0[0],W0[1]*(ch-1),vv,g+m.nz(n),m.nz(n)*(ch-1),True,ch>1)[0]; o.append([R[ns(30)-1].sum(),R[-1].sum()])
        print(name,'channels',ch,'total EPG activity at 30 s / 55 s',np.mean(o,0).round(3))
