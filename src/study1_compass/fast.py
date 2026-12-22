"""Compiled port of simulate_two_cues (same update order). Run this file to compare it with the original."""
from common import *
from numba import njit
@njit(cache=True)
def sim2(r, W, W2, v, g1, g2, l1, l2, eta=5e-5, tau=0.05, al=-8.93, D=5.19, be=0.11, vr=3.64, dt=0.0025, gd=17.0):
    T,N=g1.shape; r=r.copy(); W=W.copy(); W2=W2.copy(); R=np.zeros((T,N)); R[0]=r
    I=np.zeros(N); rn_=np.zeros(N)
    for t in range(1,T):
        s=0.0
        for n in range(N): s+=r[n]
        for n in range(N):
            x=0.0
            for m in range(N): x+=W[n,m]*g1[t,m]+W2[n,m]*g2[t,m]
            I[n]=-x
        vv=v[t]/vr
        for n in range(N):
            a=r[n-1]; b=r[(n+1)%N]
            u=al*r[n]+D*(a+b)-vv*0.5*(b-a)-be*s+I[n]+1.0
            rn_[n]=r[n]-r[n]*dt/tau+(u if u>0 else 0.0)*dt/tau
        r[:]=rn_; R[t]=r
        e=eta*abs(v[t])
        for n in range(N):
            if r[n]==0: continue
            k=e*r[n]
            for m in range(N):
                if l1: W[n,m]=max(0.0,W[n,m]+k*(1.0-g1[t,m]-gd*W[n,m]))
                if l2: W2[n,m]=max(0.0,W2[n,m]+k*(1.0-g2[t,m]-gd*W2[n,m]))
    return R,W,W2

def vm(ra, z, h):
    """Vectorised generate_ER_input."""
    k=np.log(.5)/(np.cos(.4)-1); arg=np.linspace(-np.pi,np.pi-2*np.pi/32,32)
    c=np.cos(arg[None]-(z[:,None]+np.pi))
    return h*(np.exp(k*(c-1)) if k>5 else (np.exp(k*(c+1))-1)/(np.exp(2*k)-1))

def movmean(a,w):
    """Vectorised authors' movmean (same window edges)."""
    n=len(a); i=np.arange(n); f=w//2; c=np.r_[0,np.cumsum(a)]
    hi=np.minimum(i+f,n); lo=np.where(i<=f,0,i-int(np.ceil(w/2)))
    return (c[hi]-c[lo])/(hi-lo)
def truth(T, rng, sigma=8):
    n=int(round(T/DT)); u=sigma*np.sqrt(DT)*rng.normal(size=n); v=movmean(u/DT,1000)
    z=u[0]+np.r_[0,np.cumsum(v[1:]*DT)]; return v,wrap(z)
def av_noise(T,rng): return movmean(rng.normal(0,1/np.sqrt(DT),int(round(T/DT))),16)
def noise(n,base,rng):
    x=rng.uniform(0,1,(n,32)); return base*x/x.sum(1,keepdims=True)

if __name__=="__main__":
    ra=make_network(); base=ER_BASE*ra.r_init.sum(); np.random.seed(1); T=20
    v,z=rn.generate_ground_truth(DT,T); g,_,h=rn.generate_ER_input(ra,T,v,z)
    print('ER input max diff',abs(vm(ra,z,h)-g).max())
    x=np.random.normal(size=5000); print('movmean diff',abs(movmean(x,1000)-rn.movmean(x,1000)).max(),abs(movmean(x,16)-rn.movmean(x,16)).max())
    G=[g+er_noise(g,base),g+er_noise(g,base)]; W,W2=init_W(),init_W(); ra.W,ra.W2=W.copy(),W2.copy()
    ra.simulate_two_cues(T,v=v,g=G[0],g2=G[1],learn=True,trace=True)
    R,A,B=sim2(ra.r_init,W,W2,v,G[0],G[1],True,True)
    print('EPG max diff',abs(R-ra.r_trace).max(),'W diff',abs(A-ra.W).max(),abs(B-ra.W2).max())
