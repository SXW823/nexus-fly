"""Second robustness run, decided after the first: same 50 parameter sets, 60 new models each. Resumable.
Robust means at least 40 sets in this run. Criteria: provenance/preregistered_criteria.md"""
from rewire import *
if __name__=="__main__":
    F='rewire_confirm.json'; res=json.load(open(F)) if os.path.exists(F) else []; rng=np.random.default_rng(20261223)
    with Pool(4) as pool:
        for j in range(50):
            P={k:x*rng.uniform(.75,1.25) for k,x in D0.items()}
            if j<len(res): continue
            X=go3(pool,16*10**6+1000*j,60,P,[2,4],4,[10]); V=judge3(X,[2,4],2000); res.append(json.loads(json.dumps(dict(P=P,V=V,dark={k:float(x.mean()) for k,x in X.items()}),default=float))); json.dump(res,open(F,'w')); print(j,flush=True)
    for k in('2','4'):
        for h in('RW1','RW2','RW3'): print(k,h,{q:sum(r['V'][k][h]==q for r in res) for q in('yes','no','unclear')})
        for h in('S1_S0','S1_static','S1_match','S1_rev','S2_S1','oracle_S1'): x=[r['V'][k][h][0] for r in res]; print('  ',k,h,'median %.3f'%np.median(x),'sets >0:',sum(q>0 for q in x))
