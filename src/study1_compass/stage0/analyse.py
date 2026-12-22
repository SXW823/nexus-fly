"""Stage 0, items 1, 2, 3 and 5: summary of original_100.npz."""
from common import *
d=np.load('original_100.npz'); rng=np.random.default_rng(0)
ci=lambda q:(q.mean().round(1),np.percentile(rng.choice(q,(10000,len(q))).mean(1),[2.5,97.5]).round(2).tolist())
A=d['fig2']; print('amps',d['amps'])
for i,a in enumerate(d['amps']): print(a,'err popvec',ci(A[:,i,0]),'argmax',ci(A[:,i,1]),'height',A[:,i,2].mean().round(3),'width',A[:,i,3].mean().round(1))
for x,y in((3,2),(3,1),(3,0),(2,1),(1,0)): print('amp idx',x,'-',y,'height',np.percentile(rng.choice(A[:,x,2]-A[:,y,2],(10000,100)).mean(1),[2.5,97.5]).round(3),'width',np.percentile(rng.choice(A[:,x,3]-A[:,y,3],(10000,100)).mean(1),[2.5,97.5]).round(2))
for n in('fig5','conflict'):
    X=d[n]; D=lambda a,b:np.degrees(abs(wrap(a-b)))
    print(n,'item2 final-both cue1',ci(D(X[:,2],X[:,1])),'cue2',ci(D(X[:,5],X[:,4])),'mean',ci((D(X[:,2],X[:,1])+D(X[:,5],X[:,4]))/2))
    print(n,'item5 change cue1',ci(D(X[:,1],X[:,0])),'cue2',ci(D(X[:,4],X[:,3])),'diff',ci(D(X[:,1],X[:,0])-D(X[:,4],X[:,3])))
