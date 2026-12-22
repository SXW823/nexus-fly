#!/usr/bin/env python3
"""One entry point for the archive. Works on Linux, macOS and Windows.

  python run.py setup                 download the two upstream repositories (pinned commits) into external/
  python run.py check [folder]        check file hashes and that each config.json matches the code; with the folder of
                                      original files, also check that only comments and two path lines differ
  python run.py verify                recompute one model per main experiment and compare with the archived values
  python run.py figures               redraw results/figures from the CSV tables
  python run.py list                  list all experiments
  python run.py <study> <task> [...]  run experiments, e.g.  python run.py study1 stage1_main
  python run.py all                   run every experiment (many hours of CPU time)
  python run.py export                rebuild the CSV tables in results/ (a study needs all its raw outputs)

Raw outputs go to outputs/<study>/ (not tracked by git). Paths, seeds and commands are in src/<study>/config.json.
"""
import ast, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC, OUT, EXT = ROOT / "src", ROOT / "outputs", ROOT / "external"
FOLDER = {"study1": "study1_compass", "study2": "study2_rewiring", "study3": "study3_mushroom_body"}
IMPORTS = {"study1": ["study1"], "study2": ["study1", "study2"], "study3": ["study3"]}
UPSTREAM = {
    "basnak2025": ("https://github.com/DrugowitschLab/MultimodalHDCueIntegrationSims", "4ff3d8d486ed90a61128ae9f28e61b8a3ab3ef7b"),
    "abdelrahman2021": ("https://github.com/aclinlab/CompensatoryVariability", "9f3f7e9e85117febef1ad32e3152c830570f74d3"),
}


def config(study):
    return json.loads((SRC / FOLDER[study] / "config.json").read_text(encoding="utf-8"))


def environment(study, extra=None):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(SRC / FOLDER[s]) for s in IMPORTS[study]), "PYTHONUTF8": "1",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
    return {**env, **(extra or {})}


def setup():
    for name, (url, sha) in UPSTREAM.items():
        d = EXT / name
        git = lambda *a: subprocess.run(["git", "-C", str(d), *a], capture_output=True, text=True)
        if not (d / ".git").exists() or git("rev-parse", "-q", "--verify", "HEAD").returncode:     # new, or interrupted earlier
            d.mkdir(parents=True, exist_ok=True)
            for a in (("init", "-q"), ("fetch", "-q", "--depth", "1", url, sha), ("checkout", "-q", "FETCH_HEAD")):
                p = git(*a)
                if p.returncode: sys.exit(f"git {a[0]} failed for {url}\n{p.stderr}")
        if git("rev-parse", "HEAD").stdout.strip() != sha:
            sys.exit(f"{d} is not at the pinned commit {sha}")
        print(f"ok  {name} @ {sha[:7]}")


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def statements(text):
    """Top-level statements without comments and docstrings."""
    t = ast.parse(text)
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n) is not None: n.body = n.body[1:]
    return [ast.dump(n) for n in t.body]


def check(originals=None):
    """Compare archived files with their hashes and, if given, the originals with the hashes recorded before the experiments."""
    P = json.loads((ROOT / "provenance" / "locked_files.json").read_text(encoding="utf-8")); bad = 0
    for path, e in P.items():
        new = (ROOT / path).read_bytes().replace(b"\r\n", b"\n"); ok = sha256(new) == e["archived_sha256"]
        if originals:
            old = (Path(originals) / e["original"]).read_bytes(); ok &= sha256(old) == e["locked_sha256"]
            if path.endswith(".py"):
                a, b = statements(old), statements(new)
                ok &= len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == ("path" in e["change"])
        bad += not ok
        print("ok  " if ok else "BAD ", path, "" if e["change"] == "none" else f"(edited: {e['change']})")
    for study in FOLDER:
        c = config(study); code = f"import json,{c['parameters_from'][0]} as m; print(json.dumps(m.{c['parameters_from'][1]}))"
        got = json.loads(subprocess.run([sys.executable, "-c", code], env=environment(study), check=True, capture_output=True, text=True).stdout)
        ok = set(got) == set(c["parameters"]) and all(abs(got[k] - v) < 1e-9 * max(1, abs(v)) for k, v in c["parameters"].items()); bad += not ok
        print("ok  " if ok else "BAD ", study, "config.json parameters match the code")
    sys.exit(f"{bad} problem(s)" if bad else 0)


def run_task(study, name):
    c = config(study); t = c["tasks"][name]; wd = OUT / study / t.get("folder", ""); wd.mkdir(parents=True, exist_ok=True)
    for target, source in t.get("inputs", {}).items():     # frozen choices (learning rates, training peaks, wiring angles)
        if not (wd / target).exists(): shutil.copy(SRC / FOLDER[study] / source, wd / target)
    print(f"== {study} {name}: {t['what']}", flush=True)
    log = wd / f"{name}.log"; log.unlink(missing_ok=True)
    for cmd in t["commands"]:
        script, *args = cmd.split()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"$ {cmd}\n"); f.flush()
            p = subprocess.Popen([sys.executable, "-u", str(SRC / FOLDER[study] / script), *args], cwd=wd, env=environment(study, t.get("env")), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            for line in p.stdout: sys.stdout.write(line); f.write(line)
        if p.wait(): sys.exit(f"{study} {name} failed, see {log}")


def export():
    for study in FOLDER:
        wd = OUT / study
        if not wd.exists(): print("skip", study, "(no raw outputs)"); continue
        p = subprocess.run([sys.executable, str(SRC / FOLDER[study] / "export_results.py"), str(ROOT / "results" / study)], cwd=wd, env=environment(study))
        if p.returncode: sys.exit(f"{study}: export failed. It needs the raw outputs of all experiments of the study")


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"): print(__doc__)
    elif a[0] == "setup": setup()
    elif a[0] == "check": check(*a[1:2])
    elif a[0] == "verify": sys.exit(subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_reproduction.py")]).returncode)
    elif a[0] == "figures": subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py")], check=True)
    elif a[0] == "export": export()
    elif a[0] == "list":
        for s in FOLDER:
            for n, t in config(s)["tasks"].items(): print(f"{s} {n:28s} {t['what']}")
    elif a[0] == "all":
        for s in FOLDER:
            for n in config(s)["tasks"]: run_task(s, n)
    elif a[0] in FOLDER and len(a) > 1 and all(n in config(a[0])["tasks"] for n in a[1:]):
        for n in a[1:]: run_task(a[0], n)
    else: sys.exit("Unknown command. Run  python run.py --help  or  python run.py list")


if __name__ == "__main__":
    main()
