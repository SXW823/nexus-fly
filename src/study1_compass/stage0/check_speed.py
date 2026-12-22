"""Mean |v| (sets the learning rate): turning + noise vs noise only."""
from fast import *
rng=np.random.default_rng(0); v,_=truth(2000,rng); n=av_noise(2000,rng)
print('sd true',v.std().round(2),'sd noise',n.std().round(2),'mean|v| moving',abs(v+n).mean().round(2),'still',abs(n).mean().round(2),'ratio',(abs(n).mean()/abs(v+n).mean()).round(2))
