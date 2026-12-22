# Provenance

The main analysis code was hashed before each experiment. `locked_sha256/` holds the original records (in Chinese, one file per working folder). After the experiments, comments were shortened for this archive, so most archived files no longer match those hashes.

- `locked_files.json` gives, for each of the 23 locked files, the hash recorded before the experiment (`locked_sha256`), the hash of the archived file (`archived_sha256`) and the kind of edit (`change`).
- `python run.py check` tests the archived files against `archived_sha256`.
- `python run.py check <folder>` also tests the original files: their hashes must match the records, and their code must equal the archived code once comments and docstrings are removed. The originals are not in this archive; the project lead keeps them. This check passed on 22 December 2026.
- `preregistered_criteria.md` keeps the full original header texts, including the criteria set before each run.

## What was edited

| File | Change |
| --- | --- |
| Locked files marked `comments` | Comments and docstrings shortened. No code changed. |
| `src/study1_compass/common.py`, `src/study3_mushroom_body/m0.py` | Also one line of code: the absolute local path to the upstream repository became relative. `m0.py` can also read it from the environment variable `COMPVAR_REPO`. |
| `src/study3_mushroom_body/analysis_m3/PLAN.md` | One line: the approval note became a statement of scope. |
| `locked_sha256/study3_m1.txt` | One note no longer names the project lead. Hashes and times are unchanged. |
| `src/study1_compass/exploratory/` (not locked) | `ring_alive.py` reads `robust.json` instead of a temporary file with the same first parameter set. An unused function was removed from `timing_cause.py`. |

Shared modules that had identical copies in several working folders are kept once. `run.py`, the `config.json` files, `export_results.py` and `scripts/` were written after the experiments.

## Corrections to the documents

Approval notes were removed from all documents. No result was changed. These statements were corrected or added:

- **Evidence table:** wording and sample sizes of R6; the check against the Basnak code is marked as done; a sentence on an unpublished project was generalised.
- **Study 2:** the comparison with stronger connections (S = 0.89) now says that it comes from a different experiment; the mean cost over the first three rounds after a remap was added.
- **Study 3:** M1 fine discrimination at 8% does not pass after Holm correction; for S2 in the random network of M3 the preset peak condition was not met.

## What was left out

- Raw per-model outputs and run logs.
- `m1.py` version 1, which was locked but never run, and an unused earlier draft of M1. Its hash is mentioned in `locked_sha256/study3_m1.txt`.
- The version of `rewire.py` used for the 20-model pilot, and short smoke and timing scripts.

## Original working folders

| Archive | Original folders |
| --- | --- |
| `src/study1_compass/` | `stage0`, `stage1_pilot`, `stage1`, `balance`, `stage2` |
| `src/study2_rewiring/` | `wiring`, `rewire` |
| `src/study3_mushroom_body/` | `study3_m0`, `study3_m1`, `study3_m2`, `study3_m3` |

The package versions of the original runs were not recorded. The versions in `requirements.txt` reproduce the stored values of one model from each of the eight main experiments to about 1e-10.
