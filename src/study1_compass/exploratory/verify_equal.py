"""Is dark_A == vis_A in balance.py real? Compares models and repeats both tests with independent noise."""
from balance import *
X=np.load('balance_main.npz'); S1=np.load('main.npz')
for k in('P0','P1','P2'):
    d=X[k+'|dark_A']-X[k+'|vis_A']; print(k,'per-model |dark-vis| mean %.4f max %.4f'%(abs(d).mean(),abs(d).max()),'corr %.4f'%np.corrcoef(X[k+'|dark_A'],X[k+'|vis_A'])[0,1])
d=S1['dark_A']-S1['vis_A']; print('stage1 per-model mean %.3f max %.3f'%(abs(d).mean(),abs(d).max()))
def indep(seed):
    P=D0; m=Model(seed,P,False); b=np.cumsum([ns(30),ns(25),ns(PAIR)]); n=b[-1]; v,z=heading(seed,P); vv=v+av_noise(n*DT,m.rng); W0=[1.5*w/np.linalg.norm(w) for w in m.rng.uniform(0,1,(2,32,32))]
    g=m.vis(z); g[:b[0]]=0; g+=m.nz(n); h=m.cmp(z); h[:b[1]]=0; h2=h+m.nz(n); Z=np.zeros((32,32))
    R,A,_=m.go(m.r0,W0[0],Z,vv[:b[1]],g[:b[1]],0*g[:b[1]],True,False); R,A,C=m.go(R[-1],A,W0[1],vv[b[1]:],g[b[1]:],h2[b[1]:],True,True)
    rf=circ_mean(wrap(popvec(R[-K:])-z[-K:])); Ic=(m.tun(PHI+0,PHI,m.kap)); V=A@m.vis(PHI).T; U=C@m.cmp(PHI).T
    e=[]
    for t in range(2):
        r=[]
        for _ in range(4):
            v_,dz,x=m.path(30); q=wrap(z[-1]+dz-dz[0]); L=len(q); a,b_=m.nz(L),m.nz(L)
            if t: b_=b_+m.cmp(q)
            else: a=a+m.vis(q)
            r.append(np.degrees(abs(wrap(popvec(m.go(R[-1],A,C,x,a,b_)[0])-q-rf))).mean())
        e.append(np.mean(r))
    return e+[abs(V-U).max()/V.max(),abs(A-W0[0]).mean(),np.array_equal(A,C)]
Y=[indep(8*10**6+i) for i in range(12)]; Y=np.array(Y,float); print('independent repeat: vis, dark, max rel. difference of the two learned drives, equal?'); print(Y[:,[0,1,2,4]].round(3))
