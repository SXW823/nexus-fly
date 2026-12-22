"""Recompute one model per main experiment and compare it with the value stored when the study was run.

Usage: python run.py verify
Uses the original seed of the first model of each main run; does not repeat the statistics.
Reference values: results/reference_models.json.
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "results" / "reference_models.json"
S1, S2, S3 = (ROOT / "src" / d for d in ("study1_compass", "study2_rewiring", "study3_mushroom_body"))

# name: (import folders, code that leaves a dict {quantity: value} in `out`)
CHECKS = {
    "study1/stage1_main": ([S1], """
import main
out = main.run((10**6, 10**6 + 1, main.D0, False, 'ABCDEFGHI', 10, True))"""),
    "study1/balance_main": ([S1], """
import balance
out = balance.one((5*10**6, 5*10**6 + 1, balance.D0, 10, True, balance.VAR))"""),
    "study1/stage2_main": ([S1], """
import stage2
out = stage2.one2((8*10**6, 8*10**6 + 1, stage2.D0, stage2.CON, 10))"""),
    "study2/rewire_main": ([S1, S2], """
import rewire
out = rewire.one3((13*10**6, 13*10**6 + 1, rewire.D0, [2, 4, 8], 10, rewire.AT))"""),
    "study3/m0_main": ([S3], """
import json, m0
lr = json.load(open(m0.__file__.replace('m0.py', 'm0_lr.json')))
a = m0.one((20000, lr))[0][:, 0]
out = {f'{m}|C={c}': a[i, j] for i, m in enumerate(m0.MODELS) for j, c in enumerate((10, 1))}"""),
    "study3/m1_main": ([S3], """
import numpy as np, m1
R = m1.one((40000, m1.P0, m1.MAIN, 'dprime'))[0]
out = {f'{n}|{k}|{f}|x{x:g}': R[i, j] for i, (n, k, f) in enumerate(m1.MAIN) for j, x in enumerate(m1.X)}"""),
    "study3/m2_main": ([S3], """
import m2
R = m2.one((50000, m2.P0, m2.NETS, m2.CONDS, True))[0]
out = {f'{n}|{k}|{f}|x{x:g}': R[a, i, j] for a, n in enumerate(m2.NETS) for i, (k, f) in enumerate(m2.CONDS) for j, x in enumerate(m2.X)}"""),
    "study3/m3_main": ([S3], """
import m3
R = m3.one((60000, m3.P0, m3.NETS, m3.MAINC, True))
out = {f'{n}|{k}|{f}|x{x:g}': R[a, i, j] for a, n in enumerate(m3.NETS) for i, (k, f) in enumerate(m3.MAINC) for j, x in enumerate(m3.X)}"""),
}
TAIL = "\nprint('@@' + __import__('json').dumps({k: float(v) for k, v in out.items()}))"


def compute(name):
    folders, code = CHECKS[name]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, folders)), "PYTHONUTF8": "1",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
    t = time.time()
    p = subprocess.run([sys.executable, "-c", code + TAIL], env=env, capture_output=True, text=True, encoding="utf-8")
    if p.returncode:
        return name, None, p.stderr[-1500:]
    line = [x for x in p.stdout.splitlines() if x.startswith("@@")][-1]
    return name, json.loads(line[2:]), time.time() - t


def main():
    ref = json.loads(REF.read_text(encoding="utf-8"))
    bad = 0
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        for name, val, info in ex.map(compute, CHECKS):
            if val is None:
                bad += 1
                print(f"ERROR {name}\n{info}")
                continue
            r = ref[name]
            missing = set(r) - set(val)
            diff = float(np.max([abs(val[k] - r[k]) for k in r if k in val]))     # a NaN gives NaN and fails
            # degrees in Studies 1-2, accuracy (0-1) in Study 3
            ok = not missing and diff < (1e-3 if name.startswith("study3") else 0.01)
            bad += not ok
            print(f"{'ok   ' if ok else 'DIFF '} {name:22s} {len(r):4d} values, largest difference {diff:.2e} ({info:.0f} s)")
    if bad:
        sys.exit(f"{bad} check(s) did not match")
    print("All archived reference values reproduced.")


if __name__ == "__main__":
    main()
