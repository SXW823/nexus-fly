"""Which criterion fails in each balance treatment."""
import json,numpy as np
R=json.load(open('balance_robust.json'));print(len(R))
for q in['P0','P1','P2','P3','P3_2','P3_50']:
    a=[r[q] for r in R]; g=lambda k:np.array([x[k] for x in a],float)
    h1=np.array([x['H1']=='yes' for x in a]);h3=np.array([x['H3']=='yes' for x in a])
    print(q,'both',(h1&h3).sum(),'H1',h1.sum(),'H3',h3.sum(),'norange',(g('EC')-g('EI')<45).sum(),'H3 no by',[sum(x['H3']==v for x in a) for v in('yes','no')],'dB>5',(g('dB')>5).sum(),'dH>5',(g('dH')>5).sum(),'silent>.05',(g('silent')>.05).sum(),'med S %.2f dB %.1f dH %.1f EI %.1f'%tuple(np.median(g(k)) for k in('S','dB','dH','EI')))
