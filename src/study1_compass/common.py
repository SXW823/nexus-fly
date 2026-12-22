"""Shared helpers. Uses the unmodified ra_network.py of Basnak et al. 2025 (v1.0, commit 4ff3d8d)."""
import os, sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.path.insert(0, os.environ.get("BASNAK_REPO",os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","external","basnak2025")))
os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np
import ra_network as rn

PARAMS = dict(N=32, tau=0.05, alpha=-8.93, D=5.19, beta=0.11,
              f_act=lambda x: np.maximum(0, x+1), v_rel=3.64, dt=0.0025)
DT = PARAMS["dt"]; W_NORM = 1.5; ER_BASE = 0.45
PHI = np.arange(-np.pi, np.pi, 2*np.pi/32)

def make_network():
    ra = rn.RingAttractorNetwork(PARAMS)
    for s in ("", "_2"):
        setattr(ra, "gamma_Hebb"+s, 1); setattr(ra, "gamma_postboost"+s, 1); setattr(ra, "gamma_decay"+s, 17)
    ra.eta = 5e-5
    return ra

def init_W(N=32):
    W = np.random.uniform(0, 1, (N, N))
    return W_NORM*W/np.linalg.norm(W)

def er_noise(g, base):
    n = rn.generate_ER_input_noise(g)
    return base*n/np.sum(n, axis=1, keepdims=True)

def wrap(a): return (a+np.pi) % (2*np.pi) - np.pi
def popvec(r): return np.angle(r @ np.exp(1j*PHI))
def circ_mean(a): return np.angle(np.mean(np.exp(1j*np.asarray(a)), axis=0))
def tracking_error(pos, z):
    """Mean absolute heading error (deg) after removing the constant offset."""
    d = wrap(pos-z); return np.degrees(np.mean(np.abs(wrap(d-circ_mean(d)))))
