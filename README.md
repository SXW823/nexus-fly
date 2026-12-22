# NEXUS-FLY

**Can a fly-inspired circuit learn to use an artificial sense by changing synaptic weights alone, and when does rewiring do better?**

In two simplified fruit fly circuit models, weight learning is enough to use an artificial signal when the signal reaches enough neurons through strong enough connections; rewiring robustly beat weights only in one restricted case, a compass circuit with two capped connections per neuron, and made learning worse in the mushroom body.

> **Status:** archived stage result, December 2026. Simulation only. An AI system (Claude) wrote the code, ran and analysed all experiments and drafted the texts; the project lead set the direction and reviewed the results ([who did what](ATTRIBUTION.md#ai-assistance)). **Nobody else has independently reproduced them yet.**

![S1 rewiring minus weights only in the two circuits](results/figures/rewiring_effect_by_circuit.png)

*Rule S1 removes weak connections and regrows them at random. Bars are 95% intervals (left) and 98.75% intervals (right). The two panels use different measures and cannot be compared in size, only in direction.*

**Paper:** Shixiang Wang (University of Birmingham), *When is synaptic plasticity enough? Learning an artificial sense in two fly circuit models*, preprint, Zenodo, December 2026, [doi:10.5281/zenodo.25532235](https://doi.org/10.5281/zenodo.25532235) ([PDF](paper/paper.pdf), CC BY 4.0). Not peer reviewed. Please cite this DOI if you use this work.

## 中文摘要

- **问题：** 只调突触权重，果蝇启发的神经回路模型能否学会使用人工感觉信号？什么时候重连更好？
- **结论：** 连接足够多、足够强时，只调权重就够用。每个 EPG 只有 2 条连接且强度有上限时，“剪弱留强、随机补新”稳健地胜过只调权重。在蘑菇体模型中，同类规则在全部 50 组参数下都更差。
- **边界：** 这些是模型结果，不能说明果蝇有磁感觉或会这样重连。代码、实验运行、分析和文稿由 AI（Claude）完成，项目负责人确定方向并审阅结果（[具体分工](ATTRIBUTION.md#ai-assistance)）。尚未经他人独立复现。
- **详细文档（中文）：** [学习规则证据表](docs/01_learning_rule_evidence.md)、[研究一及抑制平衡补充](docs/02_study1_compass.md)、[研究二](docs/03_study2_rewiring.md)、[研究三 M0–M3](docs/04_study3_mushroom_body.md)

## Results of the three studies

"Robust" means the same conclusion in at least 40 of 50 random parameter sets (each parameter changed by up to ±25%).

| Study | Question | Main result (original parameters) | Robustness |
| --- | --- | --- | --- |
| **1. Compass, weights only** | Can it learn a virtual compass with full connectivity? | Yes, S = 0.96 | Robust, 50 of 50 ¹ |
| | Does the compass harm vision? | No | Robust, 48 of 50 ¹ |
| | Is the compass map lost when the channel goes silent? | Yes, mostly gone after about 16–32 simulated seconds | Loss is robust, 50 of 50; its speed was only measured at the original parameters |
| | Does learning fail with fewer connections, strength per synapse fixed? | Yes: S = 0.58 with 4 per EPG neuron, 0.36 with 2 | Robust, 48 of 50 |
| | Same, with total strength compensated? | Only with 1 connection; S = 0.68 with 2 | Not robust, 21 of 50 |
| **2. Compass, rewiring** | Does "prune weak, regrow at random" (S1) beat weights only, 2 connections per EPG? | Yes, S = 0.56 against 0.37; 0.12 above the strength-matched control | Robust, 45 of 50 ² |
| | Same, 4 connections per EPG? | Yes, S = 0.73 against 0.59; 0.06 above the strength-matched control | Not robust, 39 of 50 (borderline) ² |
| **3. Mushroom body** | Weights only: how many Kenyon cells (KCs) must receive the signal? | Accuracy 0.55 with 1%, 0.64 with 3%, 0.80 with 8%, 0.97 with 30% | 1% fails and 30% succeeds in 50 of 50; 8% succeeds in only 32 of 50 |
| | Is oracle wiring better than random wiring? ³ | 0.75 against 0.64 (3% of KCs); 0.90 against 0.80 (8%) | Gain above 0.05 in 41 of 50 at both levels (just above the limit) |
| | Does S1 beat weights only? | No, worse: 0.605 against 0.642 (3%); 0.743 against 0.799 (8%) | Worse in 50 of 50 at both levels |
| | Does activity-guided rewiring (S2) beat weights only? | No, worse: 0.587 against 0.642 (3%); 0.712 against 0.799 (8%) | Worse in 50 of 50 at both levels |

**Measures.** Studies 1 and 2 use a score S: 0 is the error after training on a mismatched signal, 1 is an "ideal" wiring set by formula, which is not a strict upper limit. Study 3 uses accuracy: 0.50 is chance, 1.00 is perfect. The two measures cannot be compared directly.

¹ With the compass connected after the visual map has formed. When it was connected from the start, only 24 of 50 sets passed, because the network often fell silent.
² From a second run with more models (60 per set), decided after the first run missed the limit (36 and 32 of 50). The gain over the strength-matched control held in 44 and 34 of 50 sets.
³ Oracle wiring is a **reference that uses the known answer, not a theoretical upper limit**. Random wiring with the same share of artificial input did equally well, so the gain comes mostly from input share, not from picking the "right" connections.

More figures: [connection density](results/figures/study1_connection_density.png) · [Study 2 rules](results/figures/study2_rewiring_rules.png) · [Study 3 weights only](results/figures/study3_weights_only.png) · [Study 3 rules](results/figures/study3_rewiring_rules.png). All numbers are in [`results/`](results/).

## Scope & Limitations

**What the results support.** Under which conditions weight learning is enough to use an artificial signal in these two models, and when the tested rewiring rules help and what they cost.

**What cannot be claimed**

- That flies can learn a magnetic sense, or rewire in this way. We found no direct evidence that adult flies change partners by activity at this site of the compass circuit, and no evidence that KCs can encode an artificial magnetic signal.
- That structural plasticity is generally better or worse than weight plasticity. Only a few rules were tested.
- That the compass is a new sense. It still carries heading, which the model already represents. Only magnetic intensity (Study 3) is a new variable.
- Why the same type of rule had opposite effects in the two circuits. The models differ in several ways, and the explanation in the documents was not tested separately.
- Anything about real connectomes. No connectome data were used.

**Predictions that failed or were only partly supported**

| Prediction or explanation | Outcome | Verdict |
| --- | --- | --- |
| Activity-guided rewiring clearly beats random regrowth (Study 3) | Worse in 50 of 50 sets at both levels | Rejected, opposite direction |
| Activity-guided rewiring improves coarse but harms fine discrimination (Study 3) | Inputs did become more concentrated, but both were worse than with S1 | Rejected |
| Local rules can find good connections (Study 3) | Better than random turnover, not better than weights only | Partly supported |
| Choosing the right connections helps (Study 3) | It does, but a larger input share alone gives the same gain | Partly supported |
| Too few connections fail regardless of strength (Study 1, H2) | Mostly a lack of total strength | Not robust by the preset rule |
| An extra inhibitory input overwhelms the compass network (Study 1) | Mostly caused by connecting it too early | Corrected |
| Inhibition must be balanced after connecting (Study 1 supplement) | 48 of 50 sets passed without balancing | Not needed |

**Main limitations**

- **No independent reproduction.** AI did most of the design and all of the code, runs and analysis. The project lead reviewed the results, but nobody else has repeated them.
- **Sparse compass wiring is a theoretical probe.** In a recent [preprint](https://www.biorxiv.org/content/10.64898/2025.12.11.693783v1.full), every sensory ER neuron contacts every EPG neuron.
- **Study 2 depends on the strength cap.** In Study 1, 4 random connections made 8 times stronger reached S = 0.89 after one training round; rewiring under the cap reached 0.73 after ten. These come from separate experiments. There is no experimental basis for the cap with sparse input.
- **Rewiring has a cost when the signal changes.** After the compass mapping jumps by 180°, the rewired network is much worse in the first round (S lower by 0.22 and 0.38 with 2 and 4 connections) and ahead from the second.
- **The mushroom body rule only weakens synapses.** This may exaggerate the cost of rewiring. It was not tested.
- **Turnover speed and amount are engineering assumptions,** and limits such as 0.05 and 40 of 50 are the researchers' choices.
- **Some analyses were changed or added after seeing results.** They are marked in the documents, for example the frozen-weight test in Stage 0 and the second robustness run in Study 2.
- **Reversal and re-encoding in the mushroom body (M4) were not run.**

## Next steps, in order

1. **Let synapses recover.** Add a recovery mechanism to the mushroom body rule and test whether rewiring still costs as much. This targets the most important untested factor with the smallest change.
2. **Start from real wiring.** Use [MaleCNS](https://pubmed.ncbi.nlm.nih.gov/41279223/) or [FlyWire](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446842) as the initial wiring, beginning with olfactory input to KCs. A connectome gives **synapse counts, which are not the same as synaptic strength**, and it contains no wiring for an artificial channel, so that part remains an assumption.

## Install and reproduce

Requires Python 3.13 and git. Tested on Linux only.

```bash
python3.13 -m venv .venv && source .venv/bin/activate   # Windows: py -3.13 -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python run.py setup && python run.py check && python run.py verify
```

The last line downloads the two upstream repositories at pinned commits (about 150 MB), checks the code against its recorded hashes, and recomputes one model from each of the eight main experiments with its original seed. The recomputation took about 1.5 minutes on 4 cores.

| Command | What it does |
| --- | --- |
| `python run.py list` | Lists all experiments |
| `python run.py study3 m1_main` | Runs one experiment, here Study 3 M1 with 100 models |
| `python run.py all` | Runs everything; expect many hours |
| `python run.py export` | Rebuilds the tables in `results/`; needs the raw outputs of all experiments of a study |
| `python run.py figures` | Redraws the figures from the tables |

`verify` checks single models, not the full statistics. To repeat a full analysis, run the experiment itself. Experiments start 4 worker processes.

## Repository layout

| Path | Contents |
| --- | --- |
| `docs/` | Four documents in Chinese: evidence table, and specification plus results for each study |
| `src/study1_compass/` | Compass model, inhibition balance, connection density |
| `src/study2_rewiring/` | Rewiring rules in the compass model (imports Study 1) |
| `src/study3_mushroom_body/` | Mushroom body model, M0 to M3 (GPL) |
| `src/*/config.json` | Parameters, seeds and commands for every experiment |
| `results/` | Summary tables (CSV), reference values (JSON) and figures (PNG, PDF) |
| `paper/` | The paper: PDF, source text, figures and the scripts that build them |
| `provenance/` | Hashes and criteria recorded before the experiments, and what was edited since |

Raw simulation output (about 90 MB) is not included. It can be regenerated from the seeds.

## Licence and attribution

Different folders have different licences, listed in [LICENSE](LICENSE). Credits and changes are in [ATTRIBUTION.md](ATTRIBUTION.md).

- **Studies 1 and 2** build on **Basnak et al. 2025** (CC BY 4.0 on Zenodo, BSD 3-Clause in the code repository). Our code there is BSD 3-Clause and keeps their notice.
- **Study 3** follows the GPLv3 code of **Abdelrahman, Vasilaki & Lin 2021**, so `src/study3_mushroom_body/` is **GPL-3.0-or-later**.
- **Text, tables and figures** are CC BY 4.0.
