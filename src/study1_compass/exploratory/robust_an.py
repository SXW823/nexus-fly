"""Stage 1 parameter sets, sorted by baseline inhibition."""
from main import *
import json
s=make_network().r_init.sum(); R=json.load(open('robust.json')); rows=[]
for r in R:
    P=r['P']; J=2*P['base']*s/P['gd']; rows.append((J,P['amp'],r['S'],r['gain'],r['h3'][0],r['h3'][1],r['forget'],r['v']['H1'],r['v']['H3'],r['v']['H4'],r['EC'],r['EI']))
rows.sort(key=lambda x:x[0])
for x in rows: print(*[f'{y:.2f}' if not isinstance(y,str) else y for y in x])
