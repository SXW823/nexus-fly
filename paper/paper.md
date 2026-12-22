---
title: "When is synaptic plasticity enough? Learning an artificial sense in two fly circuit models"
author: |
  Shixiang Wang \
  University of Birmingham, United Kingdom
date: "Preprint, 22 December 2026"
abstract: |
  Animals and people can learn to use sensory signals that they did not evolve to detect. It is unclear when such learning needs new wiring and when changes in the strength of existing synapses are sufficient. We studied this question in simulations of two circuits of the fruit fly whose learning rules are constrained by experiments. In a ring-attractor model of the compass circuit, a virtual magnetic compass was added as a second sensory input. In a model of the mushroom body, artificial inputs that encode magnetic field intensity replaced a few olfactory inputs. Weight plasticity alone was sufficient in both circuits when the signal reached enough neurons through strong enough connections, and it failed when connections were few and their strength was capped. We then compared local rewiring rules with weight plasticity at a fixed number of connections. Removing weak connections and regrowing them at random improved heading accuracy in the compass circuit with two connections per neuron (score 0.56 against 0.37), and this held in 45 of 50 randomly drawn parameter sets. An analogous rule in the mushroom body reduced accuracy by 0.037 and 0.055 at the two input levels tested, and it was worse than weight plasticity in all 50 parameter sets. Regrowth guided by activity, which we had predicted to be superior, was worse still. Retraining on the final wiring showed that rewiring had improved the mushroom body connections slightly, but that continuing turnover cost more than it gained. These results suggest that the benefit of rewiring depends less on how new partners are chosen than on whether learned changes survive the turnover. The results are computational and do not show that flies have or can acquire a magnetic sense. Code and result tables are openly available at https://github.com/SXW823/nexus-fly
---

# Introduction

Nervous systems can make use of signals that they did not evolve to detect. People who wore a belt that vibrated towards magnetic north for several weeks integrated the signal into their behaviour, and some reported a change in how they perceived space (Nagel et al. 2005; König et al. 2016). Rats whose somatosensory cortex was stimulated according to the output of a head-mounted infrared detector learned to find infrared sources within about four weeks (Thomson et al. 2013). Such results show that a new channel can become useful, but they do not tell us which changes in the circuit make this possible.

Two broad possibilities exist. The new signal may reach neurons that already receive it in some form, so that learning only has to adjust the strength of existing synapses. Alternatively, the existing connections may be too few, too weak or wrongly placed, so that some of them have to be replaced. Theoretical work suggests that the second mechanism can matter. When connectivity is sparse, the choice of which synapses exist can store more information than the choice of their weights (Poirazi & Mel 2001; Knoblauch et al. 2014), and artificial networks with very few connections can be trained well if connections are repeatedly removed and new ones added during training (Bellec et al. 2018; Mocanu et al. 2018). These studies did not ask how an existing circuit with its own function takes up an additional sensory channel, or what this costs the original function.

The fruit fly *Drosophila melanogaster* offers two circuits in which the question can be posed concretely. In the compass circuit, inhibitory ring (ER) neurons carry sensory cues to EPG neurons, whose activity forms a bump that tracks the heading of the fly. The ER to EPG synapses are plastic, so that the relation between a visual scene and the heading representation is learned within minutes (Fisher et al. 2019; Kim et al. 2019), and the learning rate is modulated by dopamine neurons whose activity follows turning speed (Fisher et al. 2022). In the mushroom body, each Kenyon cell (KC) samples a small number of olfactory projection neurons, about five on average, in a largely random combination (Caron et al. 2013) with some additional structure (Zheng et al. 2022). Associative memories are formed by dopamine-gated depression of the synapses from KCs to output neurons, and this depression does not require the output neuron to fire (Hige et al. 2015). The two circuits differ in a respect that is central here. Input is dense in the first, where sensory ER neurons contact every EPG neuron (Plitt et al. 2025), and sparse in the second. There is also evidence for structural change in the second: the number of synaptic complexes formed by projection neurons that respond to a trained odour rises from about 27 to 32 within a day of appetitive conditioning (Baltruschat et al. 2021).

We used published models of both circuits (Abdelrahman et al. 2021; Basnak et al. 2025) and gave each an artificial magnetic signal. We asked three questions. Under what conditions is weight plasticity alone sufficient to use the signal? When the number of connections is fixed, can a local rewiring rule do better? And what does learning the new signal cost the original function? We tested all main conclusions in 50 randomly drawn parameter sets, and we report the predictions that failed alongside those that held.

A magnetic signal was chosen because it is a clear example of an added channel, not because flies are assumed to sense it. Whether *Drosophila* responds to magnetic fields is disputed. A large replication study found no effect on behaviour (Bassetto et al. 2023), and its conclusions have been challenged (Reppert 2024). Our simulations do not bear on that debate.

# Methods

## Compass circuit

![**The two circuits and the rewiring rules.** **(A)** In the compass model, visual and virtual compass ER neurons inhibit a ring of 32 EPG neurons through plastic synapses. **(B)** In the mushroom body model, 28 inputs project sparsely to 2,000 Kenyon cells (KCs). Four of the inputs encode magnetic field intensity. Weights change between KCs and the two output neurons; rewiring changes the connections from inputs to KCs. **(C)** All rewiring rules keep the number of connections constant. S1 removes connections with weak weights in the compass circuit and connections that are rarely co-active with their target in the mushroom body.](figures/fig1_models.png)

We used the rate model of Basnak et al. (2025), in which 32 EPG neurons with preferred headings $\phi_n$ form a ring (Fig. 1A). Their activity $r_n$ follows

$$
\tau\frac{dr_n}{dt} = -r_n + \Big[1+\alpha r_n + D(r_{n-1}+r_{n+1}) - \frac{v}{2v_r}(r_{n+1}-r_{n-1}) - \beta\sum_m r_m - \sum_m \big(W_{nm}g_m + W'_{nm}g'_m\big)\Big]_+
$$

where $v$ is the noisy self-motion signal, $g$ and $g'$ are the activities of 32 visual and 32 compass ER neurons, and $W, W'\ge 0$ are inhibitory weights. Parameters were those of the original model ($\tau = 50$ ms, $\alpha=-8.93$, $D=5.19$, $\beta=0.11$, $v_r=3.64$, time step 2.5 ms). Weights changed according to the original rule,

$$
\frac{dW_{nm}}{dt} = \eta\,|v|\,r_n\big[w_{\max}(1-g_m) - W_{nm}\big]
$$

with $\eta = 0.34$ and $w_{\max}=1/17$. An active EPG neuron thus loses inhibition from ER neurons that are active at the same time and gains inhibition from those that are silent, at a rate that grows with turning speed. The same rule and parameters applied to both channels, and none was tuned for the compass. According to the original authors' conversion, one simulated second corresponds to about 24 s of experiment.

The virtual compass read the direction of the magnetic field relative to the body and was encoded with the same tuning curves as the visual cue. Its weights started at random values, and the angle between magnetic north and the visual cue was random in each model. The simulated fly turned on the spot along a random trajectory. A typical experiment had an initial period without cues (30 s), a period with vision only (25 s) and a period of pairing in which both cues were on (32.5 s). All tests started from the saved state at the end of pairing, with weights frozen. The main test was a dark period of 30 s in which only the compass was available. We measured the mean absolute error between the population-vector heading and the true heading, relative to the offset at the end of pairing, and converted it to a score

$$
S = \frac{E_{\mathrm{mismatched}}-E}{E_{\mathrm{mismatched}}-E_{\mathrm{ideal}}}
$$

Here $E_{\mathrm{mismatched}}$ is the error of models paired with the compass signal of another model's trajectory, and $E_{\mathrm{ideal}}$ is the error with weights set to the correct mapping by formula. $S=0$ therefore means that nothing useful was learned. $S=1$ is a reference and not a strict upper limit.

Further control groups had no compass, a changing angle between the cues, frozen compass weights, no vision during pairing, a constant learning rate, or a compass that carried only noise. Learning was counted as successful if the lower limit of the confidence interval was above 0.5 for $S$ and above 0.8 for the following gain, which is the rotation of the heading representation divided by a sudden rotation of the field in the dark. Harm to vision was assessed from the error with vision alone, with a margin of 5°. Forgetting was tested by silencing the compass while the fly kept turning and the compass weights remained plastic.

To vary connection density, each EPG neuron received 32, 16, 8, 4, 2 or 1 compass inputs, chosen at random. In one version the maximum weight per synapse was fixed. In the other, compass synapses were strengthened in proportion to the missing connections so that the total available strength stayed constant. For conditions in which learning failed, we also searched for the best possible weights on the same connections by projected gradient descent, in order to separate the limits of the wiring from those of the learning rule.

## Rewiring in the compass circuit

Each EPG neuron had $K=2$, 4 or 8 compass inputs. Models were trained for ten rounds of 32.5 s, and connections changed only between rounds. Under rule S1, every synapse below half the maximum weight was removed and replaced by a randomly chosen new input. Rule S2 removed the same kind of synapse but drew new inputs with a probability proportional to the negative correlation between their activity and that of the EPG neuron. Control groups had fixed wiring (weights only), random turnover of as many synapses as in S1 (S0), or removal of the strongest instead of the weakest synapses. A strength-matched control kept its wiring, but all its compass inputs were multiplied by a constant so that the total strength equalled that of S1. An oracle wiring, chosen with knowledge of the correct mapping, served as a reference.

S1 was counted as beneficial if it exceeded S0 and exceeded weights only by more than 0.05 in $S$, in both cases judged by the lower confidence limit. We also asked whether it exceeded the strength-matched control. In a separate experiment the relation between compass and heading was rotated by 90° or 180° after training, and training continued for ten rounds.

## Mushroom body

We rewrote the model of Abdelrahman et al. (2021) in Python. It has 2,000 KCs with about six inputs each from 24 olfactory channels. Channel responses were derived by the original authors from recordings of receptor neurons (Hallem & Carlson 2006) and include trial-to-trial noise measured in projection neurons (Bhandawat et al. 2007). The response of KC $i$ to input $x$ is

$$
y_i = \Big[g\big(\textstyle\sum_j W_{ij}x_j - a\sum_{k,j}W_{kj}x_j\big)-\theta_i\Big]_+
$$

where the second term is global inhibition. Gain and inhibition were set so that about 10% of KCs responded to each stimulus. In the main network, thresholds $\theta_i$ were adjusted so that all KCs had the same average activity, which the original study called activity-dependent compensation. A network without this compensation (random network) was used as a control.

Two output neurons represented approach and avoidance. After each rewarded or punished trial, synapses from active KCs to the output neuron of the wrong behaviour were weakened in proportion to KC activity, $w \leftarrow w\,e^{-\lambda y}$. Synapses could not recover. The choice was probabilistic, with a logistic function of the difference between the outputs, and accuracy is the mean probability of the correct choice (0.5 is chance, 1.0 is perfect).

Each model first learned 100 odours, half rewarded and half punished. Four artificial inputs with Gaussian tuning to field intensity (preferred values 1/8, 3/8, 5/8 and 7/8 of the range, width 0.15) were then introduced. In a fraction $f$ of KCs, one randomly chosen olfactory connection was replaced by an artificial one with the same weight, so that the number of inputs per KC did not change. Thresholds and inhibition were recalibrated without using reward. The model was then trained to distinguish a weak from a strong field (0.25 against 0.75, 300 trials), always in the presence of one of ten neutral background odours. A fine task with eight intensities was secondary. The old odours were not rehearsed, and their accuracy after training measured the cost to the original function.

Because synapses only weaken, accuracy first rises and then falls with training. We therefore scanned the total amount of training for every group and compared groups at their own peaks, which were chosen on separate models. A group was counted as having learned the task if the lower confidence limit of its accuracy was above 0.75.

We first varied $f$ with fixed random wiring. We then compared, at $f = 3\%$ and 8%, random wiring with an oracle that used the reward labels to choose the KC, the connection to be replaced and the artificial channel. Two controls separated the reasons for any gain. The share-matched wiring gave randomly chosen KCs and channels the same share of artificial input in the total input weight as the oracle. The information-matched wiring kept the share of random wiring but chose connections by their labels.

For the rewiring experiment, training was divided into ten days with new noise. After each of the first nine days, 20% of the artificial connections were moved. The numbers of artificial connections and of inputs per KC, and the total input weight of each KC, stayed constant. S0 moved randomly chosen connections. S1 removed the artificial connections that had been least co-active with their KC during the day and placed them on random KCs. S2 removed the same connections as S1 but chose new KCs and channels in proportion to their co-activity. Each rule had its own share-matched control, which was updated in step with it. To separate the quality of the wiring from the cost of the turnover, we also retrained every group on its final wiring, starting from the output weights that existed before field training. The criterion for a benefit was the same as in the compass circuit, with a margin of 0.05 in accuracy.

## Statistics and robustness

The unit of analysis was the independently initialised model. Groups were compared within models, which shared initial networks, trajectories and noise, or stimuli. Unless stated otherwise, we used 100 models per experiment and bootstrap confidence intervals of 95%. Intervals were widened to 97.5% for the two comparisons of oracle and random wiring and to 98.75% for the four main comparisons of rewiring rules in the mushroom body.

For robustness, the sensory, noise and learning parameters, and in the mushroom body also those of the KC inputs and thresholds, were drawn independently and uniformly within ±25% of their original values. We used 50 such sets, with 20 models per set in the compass experiments and 60 in the mushroom body experiments. The recurrent connections of the ring were not varied, because they were tuned in the original model to give a stable bump. A conclusion was called robust if the criterion was met in at least 40 of the 50 sets.

Hypotheses, criteria and seeds were written down before each main experiment, and the code was recorded by its SHA-256 hash. These records were kept within the project and were not registered publicly. Thresholds such as 0.5, 0.75, 0.05 and 40 of 50 are our own choices and have no basis in the literature. Analyses that were added or changed after results had been seen are identified as post hoc in the text.

## Validation of the two models

A compiled version of the ring-attractor simulation agreed with the original code to numerical precision (differences of about 10^−15^). With learning switched on, the original model did not meet two of our limits: its heading error was 18.6° instead of below 15°, and the offset of one of two paired cues changed by 43° on average instead of less than 20°. The learned offset drifts randomly while plasticity is active. With frozen weights both limits were met (14.4° and 4.1°), and we therefore froze weights during all tests. This change was made after seeing the result. The model also reproduced the effects of cue strength on the bump, the dominance of the stronger cue in conflicts and the greater change of the less familiar cue.

The mushroom body model reproduced the central findings of the original study in 50 new models. Differences between KCs lowered accuracy from 0.71 to 0.64, and activity-dependent compensation restored it to 0.73. The original paper reports its accuracies only in figures, so we compared the direction of effects and not their exact size.

# Results

## Weight plasticity is sufficient when compass input is dense

With all 32 compass inputs connected to every EPG neuron, the model learned to use the compass. After pairing, the heading error in the dark was 13.1°, compared with 87.2° after mismatched pairing and 9.0° with ideal weights ($S=0.95$ [0.93, 0.96]). The heading representation followed rotations of the field with a gain of 1.00 [0.99, 1.01]. Models in which the compass weights were frozen did not improve (88.5°). Vision was not needed as a teacher: when only the compass was on during the pairing period, the error in the dark was similar (12.4°), but the visual map was lost over the same period, and the error with vision alone rose to 85.0°. When both cues had been present, the added compass did not harm vision. The error with vision alone was 2.8° lower [2.1, 3.5] than in models that never had a compass.

The learned map was not permanent. When the compass was silenced while the fly kept turning, $S$ fell to 0.75 after 8 s, to 0.30 after 16 s and to nearly zero after 32.5 s (Fig. 2B; post hoc). Sixteen simulated seconds correspond to about six minutes. Forgetting follows from the learning rule, because without a directional signal all weights drift towards the same value. If the fly did not turn, part of the map survived even ten pairing durations of silence ($S = 0.33$).

![**Weight learning in the compass circuit.** **(A)** Score in the dark as a function of the number of compass connections per EPG neuron. The dashed line marks the criterion for learning. Shading shows 95% confidence intervals (100 models). **(B)** Learning during pairing and forgetting during silence of the compass, with all connections present (100 models, post hoc).](figures/fig2_compass_weights.png)

These findings held at the original parameters but at first not across parameter sets. Only 24 of 50 sets met the criteria for learning and for unharmed vision. In the sets in which learning failed, 92% of models fell completely silent, and a silent network cannot learn. We initially attributed this to the additional inhibition of a second channel and compared three ways of balancing inhibition. None was needed. In that experiment the compass was connected only after the visual map had formed, and 48 of 50 sets passed without any balancing. Halving the weights or limiting their sum lowered the number to 36 sets and increased the error with vision alone. A post hoc comparison on the same 50 parameter sets confirmed that timing was the cause: 24 sets passed when the compass was present from the start and 48 when it was connected later, and the fraction of silent models fell from 44% to 2.5%. In all later experiments the compass was connected after the visual map had formed.

## Sparse and weak input limits weight plasticity

Reducing the number of compass connections lowered performance (Fig. 2A). This density experiment was a separate run in which the compass was connected after the visual map had formed, so the score with all connections (0.96) differs slightly from the 0.95 reported above. With the strength per synapse fixed, $S$ fell from 0.96 with 32 connections to 0.58 [0.53, 0.61] with four and to 0.36 [0.29, 0.41] with two. Learning thus failed at two or fewer connections, and a failure at low density was found in 48 of 50 parameter sets. Most of this loss was due to the lower total strength. When the remaining synapses were strengthened in proportion, $S$ was 0.89 with four connections and 0.68 with two, and learning failed only with a single connection. This last result was not robust (21 of 50 sets). By our original criterion, which required failure in both versions, the hypothesis of a critical connection density was therefore not robustly supported.

The search for optimal weights showed that the two kinds of failure have different origins. With two connections of fixed strength, even the best weights reached only $S=0.43$ [0.40, 0.45], so the limit lay in the connections. With a single strengthened connection the best weights reached 0.89, whereas learning reached 0.41, so the limit lay in the learning rule. The regime of few connections with capped strength is therefore the one in which rewiring could plausibly help. A preliminary test supported this: replacing random wiring with oracle wiring raised $S$ from 0.30 to 0.60 with two connections and from 0.53 to 0.80 with four, whereas an equally regular wiring that was rotated by a random angle gave no gain.

## Local rewiring improves a sparse compass input

Rule S1, which removes weak synapses and regrows them at random, improved performance at every density tested (Fig. 3A). After ten rounds with two connections per EPG neuron, $S$ was 0.56 with S1 and 0.37 with weights only, a difference of 0.19 [0.17, 0.22]. With four connections the scores were 0.73 and 0.59 (difference 0.15 [0.13, 0.17]). Random turnover did not help (0.36 and 0.58), nor did removing the strongest synapses (0.37 and 0.60). The error with vision alone did not increase.

![**Rewiring in the compass circuit.** **(A)** Score after ten rounds of training with two or four connections per EPG neuron (100 models, 95% confidence intervals). **(B, C)** Score before and after the relation between compass and heading was rotated by 180° (100 separate models, 95% confidence intervals).](figures/fig3_compass_rewiring.png)

Part of this gain came from stronger inhibition, since rewired networks had a larger total weight. S1 still exceeded the strength-matched control by 0.12 [0.10, 0.14] with two connections and by 0.06 [0.05, 0.07] with four. That control used a single factor for the whole network and allowed synapses to exceed the maximum weight. In three stricter variants, which were added after the first results had been reviewed and which matched each EPG neuron separately, S1 remained better by 0.06 to 0.32.

The rule works because in this circuit a weak synapse is an uninformative one. An ER neuron that is active together with its EPG target loses its inhibitory weight and then occupies one of the few available connections without contributing. Removing it frees a place that a random replacement usually fills well, because about two thirds of all possible partners lie far enough from the preferred direction to be useful. With two connections, S1 raised the share of such inputs from 69% to 95%. The same argument explains why choosing partners by activity (S2) brought no meaningful further gain, although it needed fewer replacements (47 instead of 75 per model).

The advantage was robust with two connections per neuron but not with four. In a first run with 20 models per parameter set, S1 met the criterion in 36 and 32 of 50 sets, and many of the remaining sets were inconclusive. We then repeated the test with 60 new models per set, with the parameter sets and criteria unchanged, and decided beforehand that this second run would count. It gave 45 and 39 of 50 sets. The decision to enlarge the sample was made after seeing the first result, and the value for four connections should be regarded as borderline.

Specialised wiring had a price when the world changed. After the relation between compass and heading was rotated by 180°, networks with S1 performed much worse than networks with weights only in the first round, by 0.22 [0.18, 0.27] with two connections and by 0.38 [0.31, 0.45] with four (Fig. 3B, C). They were ahead again from the second round onwards. No such cost appeared after a rotation of 90°.

## Weight plasticity in the mushroom body depends on how many cells receive the signal

In the mushroom body, weight plasticity could not compensate for a lack of input. When 1% of KCs received the artificial signal, accuracy reached only 0.55 even at the best amount of training. It rose to 0.64 with 3%, 0.80 with 8% and 0.97 with 30% (Fig. 4A). The failure at 1% and the success at 30% held in all 50 parameter sets. The level of 8% was borderline, since learning succeeded in 32 sets. The random network, which lacks compensation between KCs, did not learn the task at any level and reached 0.64 with 30%.

Several observations limit this success. The network needed a background odour, because a single artificial input rarely brought a KC to threshold; without the odour, accuracy at 30% was 0.55. With unfamiliar background odours, accuracy at 8% fell from 0.80 to 0.67. On the fine task it was 0.76 at 8%, which does not exceed the criterion after correction for multiple comparisons ($p=0.17$).

![**Weights only and reference wirings in the mushroom body.** **(A)** Accuracy at the best amount of training against the fraction of KCs that receive the field signal. The dashed line marks the criterion for learning. **(B)** Accuracy of four wirings with the same number of artificial connections. Random and information-matched wirings have the same share of artificial input in the total input weight, as do share-matched and oracle wirings. Confidence intervals (95% in A, 97.5% in B; 100 models) are mostly smaller than the symbols.](figures/fig4_mushroom_weights.png)

The original function was affected by training and hardly at all by the replacement of connections. Replacing one input in 30% of KCs lowered accuracy for the old odours by less than 0.01. Training on the field to its peak lowered it by 0.067 [0.059, 0.074], and this was equally true of networks without any artificial connections. Interleaving old odours with field trials did not help. It reduced accuracy for the old odours further, to 0.55, because the learning rule can only weaken synapses and additional trials bring all weights closer to zero.

## Better wiring helps mainly through a larger input share

Oracle wiring exceeded random wiring by 0.108 [0.101, 0.115] at 3% and by 0.100 [0.093, 0.107] at 8% (Fig. 4B). Both gains passed the margin of 0.05, although only just robustly (41 of 50 sets each). They did not show that the oracle had found the right partners. The oracle favoured positions at which the artificial input made up a larger share of a KC's total input, 0.39 and 0.34 compared with 0.18 and 0.19 in random wiring. When random KCs and random channels were given the same share, accuracy equalled that of the oracle (differences of −0.001 and −0.005). Choice did matter when the share was held constant, as the information-matched wiring exceeded random wiring by 0.066 and 0.053. Both ways of improving the input are thus open to a rewiring rule. The two matched controls were added after a preliminary run and before the main experiment.

## Continuing turnover makes rewiring worse than weight plasticity in the mushroom body

In contrast to the compass circuit, rewiring lowered performance in the mushroom body (Fig. 5A, B). S1 and S2 were both better than random turnover, so the choice of connections had some value. Both were nevertheless worse than leaving the wiring unchanged. S1 fell short of weights only by 0.037 [0.032, 0.042] at 3% and by 0.055 [0.049, 0.062] at 8%, and S2 by 0.055 [0.050, 0.060] and 0.087 [0.079, 0.094]. The direction was the same in all 50 parameter sets at both levels.

![**Rewiring in the mushroom body.** **(A, B)** Accuracy when learning and rewiring proceed together (filled symbols, with 98.75% confidence intervals mostly smaller than the symbols) and after retraining on the final wiring (open symbols); 100 models. **(C)** Difference from weights only as a function of the share of artificial connections moved each night. Values for 20% are from the main experiment, the others from a separate run with 40 models.](figures/fig5_mushroom_rewiring.png)

We had predicted that S2 would clearly outperform S1 here. In the compass circuit most random partners are suitable, whereas in the mushroom body useful connections should be rarer and guidance should therefore matter more. The opposite occurred. S2 was worse than S1 by 0.018 [0.013, 0.022] and 0.031 [0.024, 0.039], again in all 50 sets. As expected, S2 concentrated the artificial connections on fewer KCs (132 instead of 151 at 8%). We had expected this to improve coarse discrimination at the expense of fine discrimination, but after retraining on the final wiring both were lower than with S1.

Retraining also showed where the loss came from. On its own final wiring, S1 exceeded weights only by 0.027 [0.021, 0.033] and 0.033 [0.028, 0.039]. The wiring had therefore improved, but by less than our margin, and by no more than in the share-matched control. Learning during turnover, however, was worse than learning on the same final wiring by 0.06 to 0.09 for S1. The cost of turnover was larger than its benefit. Slower turnover reduced the loss without producing a gain: when only 5% of the artificial connections were moved each night, S1 was still 0.009 and 0.011 below weights only, and at 40% it was 0.067 and 0.122 below (Fig. 5C).

A post hoc analysis suggests why turnover is costly. At the end of training, KCs that had just received an artificial connection retained 16% of their initial output weight, compared with 36% in KCs that had kept theirs, and the weakening of their synapses was much less selective for one of the two field strengths. New connections thus arrived at cells whose outputs had already been worn down, while the selective changes learned earlier stayed behind in cells that had lost the signal.

Two secondary comparisons show how strongly performance depended on the amount of artificial input. When the number of artificial connections was allowed to grow, it increased by about half and accuracy with S1 rose to 0.681 and 0.846, above weights only, but after retraining random turnover gained as much. Strengthening the existing artificial connections beyond their original weights, without any rewiring, also exceeded weights only (0.666 and 0.827).

Rewiring caused no clear additional loss of the old odour memories, which differed from weights only by less than the margin of 0.03 in all parameter sets.

![**The effect of rewiring across parameter sets.** Each point is the difference between S1 and weights only in one of 50 randomly drawn parameter sets (60 models each). Horizontal bars show medians, which differ slightly from the differences at the original parameters given in the text. Dashed lines mark the margin of 0.05 required for a benefit. The two panels use different measures, so only the direction of the effects can be compared.](figures/fig6_robustness.png)

# Discussion

In both circuits, changing the weights of existing synapses was enough to make an artificial signal useful, provided that the signal reached enough neurons through strong enough connections. Rewiring was not generally superior. It gave a robust advantage in one condition, a compass circuit with two capped connections per neuron, and it was consistently harmful in the mushroom body (Fig. 6).

## Why the two circuits differ

The two models differ in several ways, and we did not manipulate these differences separately. The following explanation is therefore a hypothesis. In the compass circuit, learning and rewiring act on the same synapses. A weak weight is itself the result of learning, and it indicates that the connection is of little use. Removing it discards almost nothing, while the strong synapses that carry the map are left in place. In the mushroom body, the connections that are rewired lie one stage upstream of the synapses that learn. Moving an artificial input to another KC leaves the learned output weights behind, and the new KC starts with weights shaped by other stimuli. The learning rules add to this difference. ER to EPG synapses can recover, whereas the KC output synapses in our model can only weaken.

This view leads to a more general expectation. Rewiring should help when the criterion for removal reflects what a connection has contributed to learning, and when learned changes elsewhere do not depend on the connection staying in place. Methods for training sparse artificial networks satisfy the first condition, since they remove the smallest of the trained weights (Mocanu et al. 2018), and they keep adjusting all other weights in both directions. Our mushroom body rules had no access to the output weights. A rule that protected KCs with strongly modified outputs might perform better, but it would require information about the output synapses to reach the input side of the cell, which the present model does not provide.

The share-matched control points to a further lesson. Without it, the advantage of the oracle would have looked like evidence for finding the right partners. A similar caution applies to the strength-matched control in the compass circuit. Changes in wiring usually also change the amount of input, and comparisons between structural and synaptic plasticity can be misleading if the two are not separated. Theoretical work on KC-like expansion layers likewise shows that the best degree of connectivity depends on whether input synapses are random or shaped by supervised learning (Litwin-Kumar et al. 2017).

## Predictions that failed

Several of our expectations were wrong, and we consider these results informative. We expected a second inhibitory channel to overwhelm the compass circuit unless inhibition was balanced, but the timing of the connection was decisive. We expected a critical number of connections regardless of their strength, and found mostly a lack of total strength. We expected activity-guided regrowth to be superior in the mushroom body, and it was inferior in every parameter set. The last result also weakens the explanation we gave for the equality of S1 and S2 in the compass circuit, namely that suitable partners are abundant there. Abundance may contribute, but scarcity alone did not make guidance useful.

## Limitations

The biological scope of the results is narrow. In the fly, sensory ER neurons contact every EPG neuron (Plitt et al. 2025), so sparse compass wiring is a theoretical condition and not a description of the circuit. We found no direct evidence that adult flies replace ER to EPG partners according to activity. The same preprint reports that plasticity in this circuit depends on an octopamine signal that the present model does not contain. In the mushroom body, structural change has been observed after appetitive learning with one odour, and it is not known which KCs the additional connections reach (Baltruschat et al. 2021). Turnover in our compass model took place every 13 minutes of equivalent time, which is much faster than known structural changes.

The results also depend on modelling choices. The advantage of rewiring in the compass circuit presupposes a cap on the strength of individual synapses. In the density experiment, four random connections that were made eight times stronger reached $S=0.89$ after a single round, compared with 0.73 for S1 after ten rounds in the rewiring experiment. Where synapses can strengthen freely, rewiring may thus be unnecessary. In the mushroom body, the inability of synapses to recover may exaggerate the cost of turnover, which we did not test. The rate and amount of turnover are engineering assumptions. In the uncompensated random network, S2 did not meet our condition that the best amount of training lie inside the scanned range, and we draw no conclusion from that case. Neither model used connectome data.

Finally, a virtual compass is a new sensor but not a new variable, because heading is already represented in the circuit. Only the field intensity in the mushroom body was new to the model. Neither simulation says anything about what an animal would perceive.

## Outlook

The most direct test of our explanation would be to allow KC output synapses to recover and to ask whether rewiring still carries the same cost. If the cost disappears, the difference between the circuits lies mainly in the learning rule. If it persists, the separation between the site of rewiring and the site of learning is the more likely cause. A second step would be to replace random initial wiring with measured wiring from the adult connectomes (Berg et al. 2025; Dorkenwald et al. 2024). These data contain synapse counts and not synaptic strengths, and they cannot specify how an artificial channel would be connected.

# Conclusion

Weight plasticity was sufficient for learning an artificial sense in two models of fly circuits when the new signal was carried by enough input of sufficient strength. When it was not, rewiring helped in one circuit and hurt in the other, a pattern consistent with the idea that rewiring is useful only where the removal of a connection does not also discard what has been learned. Whether this holds in animals is an open question that these simulations can sharpen but not answer.

# Data and code availability {.unnumbered}

The code is open source. All code, parameters, seeds, summary tables and records of the preset criteria are publicly available at <https://github.com/SXW823/nexus-fly>. The code of the compass studies and the scripts that run the experiments and draw the figures are released under the BSD 3-Clause licence. The mushroom body code is released under the GNU General Public License, version 3 or later, because it follows GPL-licensed code by Abdelrahman et al. (2021). Raw simulation output is not included but can be regenerated from the seeds. One model from each of eight main experiments was recomputed from the archived code and agreed with the stored values; the full set of simulations has not been rerun, and nobody outside the project has reproduced the results.

# Use of artificial intelligence {.unnumbered}

The initial research proposal was developed by the author in discussion with OpenAI's GPT models. The project was then carried out with extensive use of Claude, an AI system developed by Anthropic. Claude searched the literature, drafted hypotheses, controls and criteria, wrote the code, ran and analysed the simulations, and drafted this manuscript. The author set the research question and direction, decided whether to continue after the main stages, reviewed specifications and results, and requested changes. One density experiment and the first compass rewiring experiment were run under a general go-ahead and reviewed afterwards. The author takes full responsibility for the content. The checks of code and numbers were also made with Claude and are not independent. Google's Gemini was used to review a draft of the manuscript, and its comments were checked before changes were made.

# Acknowledgements {.unnumbered}

This work builds on code published by the authors of Basnak et al. (2025) and Abdelrahman et al. (2021), who have not reviewed or endorsed it.

# Licence {.unnumbered}

© 2026 Shixiang Wang. This article is distributed under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). The code has separate licences, stated under Data and code availability.

# References {.unnumbered}

::: {.refs}

Abdelrahman NY, Vasilaki E, Lin AC (2021). Compensatory variability in network parameters enhances memory performance in the *Drosophila* mushroom body. *PNAS* 118(49), e2102158118. [doi:10.1073/pnas.2102158118](https://doi.org/10.1073/pnas.2102158118)

Baltruschat L, Prisco L, Ranft P, Lauritzen JS, Fiala A, Bock DD, Tavosanis G (2021). Circuit reorganization in the *Drosophila* mushroom body calyx accompanies memory consolidation. *Cell Reports* 34(11), 108871. [doi:10.1016/j.celrep.2021.108871](https://doi.org/10.1016/j.celrep.2021.108871)

Basnak MA, Kutschireiter A, Okubo TS, Chen A, Gorelik P, Drugowitsch J, Wilson RI (2025). Multimodal cue integration and learning in a neural representation of head direction. *Nature Neuroscience* 28(8), 1729–1740. [doi:10.1038/s41593-024-01823-z](https://doi.org/10.1038/s41593-024-01823-z)

Bassetto M, Reichl T, Kobylkov D, Kattnig DR, Winklhofer M, Hore PJ, Mouritsen H (2023). No evidence for magnetic field effects on the behaviour of *Drosophila*. *Nature* 620, 595–599. [doi:10.1038/s41586-023-06397-7](https://doi.org/10.1038/s41586-023-06397-7)

Bellec G, Kappel D, Maass W, Legenstein R (2018). Deep Rewiring: training very sparse deep networks. *International Conference on Learning Representations*. [arXiv:1711.05136](https://arxiv.org/abs/1711.05136v4)

Berg S, Beckett IR, Costa M, et al. (2025). Sexual dimorphism in the complete connectome of the *Drosophila* male central nervous system. *bioRxiv*, preprint. [doi:10.1101/2025.10.09.680999](https://doi.org/10.1101/2025.10.09.680999)

Bhandawat V, Olsen SR, Gouwens NW, Schlief ML, Wilson RI (2007). Sensory processing in the *Drosophila* antennal lobe increases reliability and separability of ensemble odor representations. *Nature Neuroscience* 10, 1474–1482. [PubMed 17922008](https://pubmed.ncbi.nlm.nih.gov/17922008/)

Caron SJC, Ruta V, Abbott LF, Axel R (2013). Random convergence of olfactory inputs in the *Drosophila* mushroom body. *Nature* 497, 113–117. [doi:10.1038/nature12063](https://doi.org/10.1038/nature12063)

Dorkenwald S, Matsliah A, Sterling AR, et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124–138. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)

Fisher YE, Lu J, D'Alessandro I, Wilson RI (2019). Sensorimotor experience remaps visual input to a heading-direction network. *Nature* 576, 121–125. [doi:10.1038/s41586-019-1772-4](https://doi.org/10.1038/s41586-019-1772-4)

Fisher YE, Marquis M, D'Alessandro I, Wilson RI (2022). Dopamine promotes head direction plasticity during orienting movements. *Nature* 612, 316–322. [doi:10.1038/s41586-022-05485-4](https://doi.org/10.1038/s41586-022-05485-4)

Hallem EA, Carlson JR (2006). Coding of odors by a receptor repertoire. *Cell* 125(1), 143–160. [doi:10.1016/j.cell.2006.01.050](https://doi.org/10.1016/j.cell.2006.01.050)

Hige T, Aso Y, Modi MN, Rubin GM, Turner GC (2015). Heterosynaptic plasticity underlies aversive olfactory learning in *Drosophila*. *Neuron* 88(5), 985–998. [doi:10.1016/j.neuron.2015.11.003](https://doi.org/10.1016/j.neuron.2015.11.003)

Kim SS, Hermundstad AM, Romani S, Abbott LF, Jayaraman V (2019). Generation of stable heading representations in diverse visual scenes. *Nature* 576, 126–131. [doi:10.1038/s41586-019-1767-1](https://doi.org/10.1038/s41586-019-1767-1)

Knoblauch A, Körner E, Körner U, Sommer FT (2014). Structural synaptic plasticity has high memory capacity and can explain graded amnesia, catastrophic forgetting, and the spacing effect. *PLoS ONE* 9(5), e96485. [doi:10.1371/journal.pone.0096485](https://doi.org/10.1371/journal.pone.0096485)

König SU, Schumann F, Keyser J, Goeke C, Krause C, Wache S, et al. (2016). Learning new sensorimotor contingencies: effects of long-term use of sensory augmentation on the brain and conscious perception. *PLoS ONE* 11(12), e0166647. [doi:10.1371/journal.pone.0166647](https://doi.org/10.1371/journal.pone.0166647)

Litwin-Kumar A, Harris KD, Axel R, Sompolinsky H, Abbott LF (2017). Optimal degrees of synaptic connectivity. *Neuron* 93(5), 1153–1164. [doi:10.1016/j.neuron.2017.01.030](https://doi.org/10.1016/j.neuron.2017.01.030)

Mocanu DC, Mocanu E, Stone P, Nguyen PH, Gibescu M, Liotta A (2018). Scalable training of artificial neural networks with adaptive sparse connectivity inspired by network science. *Nature Communications* 9, 2383. [doi:10.1038/s41467-018-04316-3](https://doi.org/10.1038/s41467-018-04316-3)

Nagel SK, Carl C, Kringe T, Märtin R, König P (2005). Beyond sensory substitution: learning the sixth sense. *Journal of Neural Engineering* 2(4), R13–R26. [PubMed 16317228](https://pubmed.ncbi.nlm.nih.gov/16317228/)

Plitt MH, Turner-Evans DB, Co JC, Layden A, Eddison M, Ray RP, Jayaraman V, Fisher YE (2025). Octopamine instructs head direction plasticity. *bioRxiv*, preprint. [doi:10.64898/2025.12.11.693783](https://doi.org/10.64898/2025.12.11.693783)

Poirazi P, Mel BW (2001). Impact of active dendrites and structural plasticity on the memory capacity of neural tissue. *Neuron* 29(3), 779–796. [doi:10.1016/S0896-6273(01)00252-5](https://doi.org/10.1016/S0896-6273%2801%2900252-5)

Reppert SM (2024). Magnetic field effects on behaviour in *Drosophila*. *Nature* 629, E1–E2. [doi:10.1038/s41586-024-07319-x](https://doi.org/10.1038/s41586-024-07319-x)

Thomson EE, Carra R, Nicolelis MAL (2013). Perceiving invisible light through a somatosensory cortical prosthesis. *Nature Communications* 4, 1482. [doi:10.1038/ncomms2497](https://doi.org/10.1038/ncomms2497)

Zheng Z, Li F, Fisher C, Ali IJ, Sharifi N, Calle-Schuler S, et al. (2022). Structured sampling of olfactory input by the fly mushroom body. *Current Biology* 32(15), 3334–3349. [doi:10.1016/j.cub.2022.06.031](https://doi.org/10.1016/j.cub.2022.06.031)

:::
