# Attribution and licences

The licence of each folder is listed in [LICENSE](LICENSE). This page credits the original work and states what was changed.

## Studies 1 and 2: Basnak et al. 2025

- **Paper:** Basnak MA, Kutschireiter A, Okubo TS, Chen A, Gorelik P, Drugowitsch J, Wilson RI. Multimodal cue integration and learning in a neural representation of head direction. *Nature Neuroscience* 28(8):1729–1740 (2025). [doi:10.1038/s41593-024-01823-z](https://doi.org/10.1038/s41593-024-01823-z)
- **Code:** [DrugowitschLab/MultimodalHDCueIntegrationSims](https://github.com/DrugowitschLab/MultimodalHDCueIntegrationSims), v1.0, commit `4ff3d8d`, archived at [Zenodo record 13270653](https://zenodo.org/records/13270653).
- **Licence:** the Zenodo record states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (checked on 22 December 2026). The `LICENSE` file inside the code repository is BSD 3-Clause, © 2022–2024 Albert Chen, Anna Kutschireiter and Jan Drugowitsch. This archive follows both: attribution and a statement of changes here, and the original BSD notice in [LICENSES/BSD-3-Clause-Basnak2025.txt](LICENSES/BSD-3-Clause-Basnak2025.txt).

**Changes made:**

- The original class is imported unmodified for Stage 0 of Study 1. It is not redistributed here.
- `fast.py` is a compiled port of the two-cue simulation, cue inputs, trajectories and noise. Running it compares it with the original step by step.
- The second sensory channel was turned into a virtual compass. New protocols, control groups, connection-density limits, inhibition-balance treatments and rewiring rules were added.
- The gradient-based search for the best possible weights is new.

The original authors have not reviewed or endorsed this work.

## Study 3: Abdelrahman, Vasilaki & Lin 2021

- **Paper:** Abdelrahman NY, Vasilaki E, Lin AC. Compensatory variability in network parameters enhances memory performance in the *Drosophila* mushroom body. *PNAS* (2021). [doi:10.1073/pnas.2102158118](https://doi.org/10.1073/pnas.2102158118)
- **Code and data:** [aclinlab/CompensatoryVariability](https://github.com/aclinlab/CompensatoryVariability), commit `9f3f7e9`, GPLv3.
- **Licence:** `src/study3_mushroom_body/` is released under GPL-3.0-or-later, because it was written with reference to that GPLv3 code.

**Changes made (December 2026):**

- The benchmark was rewritten in Python (`m0.py`). Parameters come from the original MATLAB code.
- Thresholds and inhibition are solved numerically instead of by gradient descent, and every model uses a new set of odours.
- `m1.py`, `m2.py` and `m3.py` add the artificial magnetic-intensity channels, the oracle and matched wirings, and the rewiring rules.

**Data are not redistributed.** The odour responses (Hallem & Carlson 2006, converted to projection-neuron responses by the original authors, file `hallem_olsen.mat`) and the tuned model fly are read from the upstream repository after `python run.py setup`. The noise values in `m0.py` are from Bhandawat et al. 2007, as used in the upstream code.

The original authors have not reviewed or endorsed this work.

## AI assistance

The project lead developed the initial research proposal in discussion with OpenAI's GPT models. The project was then carried out with extensive use of Claude, an AI system by Anthropic.

**What Claude did**

- **Literature:** searched for and summarised the papers, and wrote the learning-rule evidence table.
- **Design:** drafted the hypotheses, controls, thresholds and decision rules. Many modelling choices are Claude's, such as the turnover rate and the number of training days in Study 3.
- **Code:** wrote all code in this repository, including the Python ports of the published models. The upstream code it builds on is credited above.
- **Runs and analysis:** ran all simulations, did the statistics, the robustness tests and the exploratory checks, and drew the figures.
- **Writing:** drafted the paper, and wrote the documents, the README and this page.
- **Review:** prepared this archive and checked code, numbers and sources. This is not an independent check, because the same AI system wrote the work. Google's Gemini was used to review a draft of the manuscript, and its comments were checked before changes were made.

**What the project lead did** ([SXW823](https://github.com/SXW823))

- Set the research question and the direction, including the comparison of synaptic and structural plasticity.
- Decided whether to go on after the main stages. Study 1 Stage 2 and Study 2 were designed and run by Claude under a general go-ahead and reviewed afterwards.
- Reviewed the specifications and results and asked for changes. Examples are judging the mushroom body model only after training to its peak, reporting absolute accuracy, and separating wiring loss from forgetting.
- Decided when to stop and what to publish.

Nobody outside the project has reproduced the results.
