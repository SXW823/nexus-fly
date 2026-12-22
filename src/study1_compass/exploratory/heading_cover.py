"""Do the last 20 s of the vision-only phase cover all headings?"""
from main import *
P=D0; w=[]; q=[]
for s in range(200):
    v,z=heading(5*10**6+s,P); h=np.histogram(z[ns(35):ns(55)],bins=32,range=(-np.pi,np.pi))[0]; w.append(h.min()/h.mean()); q.append(h.max()/h.mean())
w=np.array(w); print('least-visited heading / average: median %.2f, min %.2f; most-visited max %.2f; models with an unvisited bin %d of 200'%(np.median(w),w.min(),max(q),(w==0).sum()))
