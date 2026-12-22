# Preregistered criteria

Header texts of the locked files as written before the main runs. The code headers were shortened for the archive; the full text is kept here. Three mentions of the project lead by name were reworded. Seed numbers, file names and commands refer to the original working folders. The criteria for M3 are in [PLAN.md](../src/study3_mushroom_body/analysis_m3/PLAN.md), those for the balance supplement and Stage 1 also in [docs](../docs/02_study1_compass.md).

## `study1_compass/main.py`

```text
Study 1, Stage 1. Nine groups A-I; H1, H3, H4. Written and hashed before the first run of group A.
python main.py main 100 | robust 50 20 | enc 100 | smoke 2
```

## `study1_compass/balance.py`

```text
Inhibition-balance experiment (P0-P3). Written and hashed before any run of the treatments.
python balance.py check 100 | main 100 | robust 50 20 | smoke
Choices fixed here: group B is the untouched original network for every treatment; S for H1 uses each treatment's own C and I;
K2 compares dark error of A with P0 on P0's own scale; if E_C - E_I < 45 deg the task has no range and H1 counts as 'no'.
```

## `study1_compass/stage2.py`

```text
Study 1, Stage 2: compass->EPG in-degree K. Written and hashed before any main run.
python stage2.py smoke | main 100 | robust 50 20 | opt 20
Compass connected after the visual map exists (0-55 s absent), no balancing. 'raw' = same weight cap; 'comp' = every compass
synapse 32/K times stronger (cap and initial weight scaled, learning speed per synapse unchanged).
Fixed-scale score S = (E_C32-E_x)/(E_C32-E_I32). H2 yes: K=32 CI low>.5 and from some K on all sparser CI high<.5, in both versions.
H2 no: all CI low>.5 in both versions, or K=32 CI high<.5. Otherwise unclear.
```

## `study2_rewiring/wiring.py`

```text
Gate test before any structural-plasticity model: at the same number of connections and the same weight cap ('raw'), how much could choosing the RIGHT connections help?
No rewiring rule is simulated. Wiring is set by an oracle that knows the compass-to-heading relation. Written and hashed before running.
Wirings: rand (Stage 2), oracle (inputs that fire when the bump is delta away from the EPG), rot (same regular pattern, rotated by a random angle: regular but unmatched).
delta per K is chosen on separate models (seeds 10e6+) by learned dark error, then fixed; test on 100 new models (11e6+). Weights always learned by the unchanged rule.
Fixed-scale S as in Stage 2 (full density C and I of the same models). Worth pursuing: for some K<=4, S(oracle)-S(rand) has 95% CI low > 0.1 AND S(oracle)-S(rot) CI low > 0.
Not worth: CI high < 0.1 for all K<=4. Otherwise unclear. 0.1 is a researcher's choice.
python wiring.py select 12 | test 100 | best 20 | smoke
```

## `study2_rewiring/rewire.py`

```text
Study 2 (structural plasticity in the compass circuit): do LOCAL rewiring rules capture the benefit that the oracle wiring showed?
Every EPG always has K compass inputs, same weight cap ('raw'), same learning rule. Total pairing = ROUNDS x 32.5 s, both cues on; wiring changes only between rounds.
static  weights only, same total training
S1      local rule: a synapse whose learned weight is below TH x cap is removed and replaced by a random new partner
S0      yoked control: same number of replacements per round as S1 in that model, at random synapses, random new partners
S1rev   yoked control: same number, but removes the STRONGEST synapses
S2      removes like S1, but the new partner is drawn in proportion to how anticorrelated its activity was with the EPG in the last round (strong assumption)
oracle  fixed wiring from the gate test (delta 120 deg)
match   no rewiring, but every compass synapse multiplied so that total compass strength equals S1's in the same model (is the gain just more inhibition?)
Pilot (20 models, seeds 12e6+) was seen before locking; 'match', RW3 and the threshold check were added after it, before any main run.
New synapses start at the initial random weight. python rewire.py smoke | pilot 20 | main 100 | robust 50 20

judge3: RW1 (local rule works): S(S1)-S(S0) CI low>0 AND S(S1)-S(static) CI low>0.05. no: either CI high below that limit. RW2: S1 vision error not more than min(5, half B) above static (CI high). RW3 (more than strength): S(S1)-S(match) CI low>0; no: CI high<=0. K=2 and K=4 are primary, K=8 secondary.
```

## `study2_rewiring/rewire_confirm.py`

```text
Independent repeat of 'rewire.py robust', decided AFTER seeing it (36 and 32 of 50 sets passed RW1; most others 'unclear').
Same 50 parameter sets, same rules and criteria (rewire.py unchanged), all-new models (seeds 16e6+), 60 instead of 20 models per set.
Fixed in advance: both runs are reported; a claim counts as robust only if >=40 sets are 'yes' in THIS run; no further repeats. Resumable.
```

## `study2_rewiring/review_checks.py`

```text
Two checks asked for in the review of Study 2 (2026-12-22). Criteria fixed before running. rewire.py is unchanged.
A) match 100: is S1 still better than strength-matched RANDOM wiring under stricter matching? Same 100 models as rewire.py main (13e6+), so S1/static must reproduce it.
   net   original control: ONE constant multiplier for the whole network, taken from the final totals, applied from round 1. Breaks the per-synapse cap (cap x multiplier).
   epg   one constant multiplier per EPG (final totals of that EPG). Also breaks the cap.
   dyn   per EPG and per round: after every round the multiplier is reset so this EPG's total equals S1's after that round. Also breaks the cap.
   fill  inside the cap: static wiring after round 10, each EPG's weights raised (proportionally, clipped at the cap, remainder to the others) to S1's total for that EPG. No multiplier.
   RW3 for each control: yes if S(S1)-S(control) CI low>0, no if CI high<=0.
B) flip 100: after 10 rounds the compass-heading relation jumps by 180 or 90 deg (vision unchanged), 10 more rounds. New models (17e6+).
   static; S1 (keeps rewiring); S1frz (S1's wiring, no more rewiring, weights still learn); S0 (yoked random turnover to S1).
   Cost of specialisation (primary: 180 deg, mean of rounds 1-3 after the jump): yes if S(S1frz)-S(static) CI high<0. Rewiring repairs it: yes if S(S1)-S(static) CI low>0 at round 10.
```

## `study3_mushroom_body/m0.py`

```text
NEXUS-FLY 研究三 M0：复现 Abdelrahman, Vasilaki & Lin 2021 (PNAS) 的基准模型，不接入人工信号。
参数取自作者仓库 aclinlab/CompensatoryVariability (GPLv3, commit 9f3f7e9)，程序独立重写；因参考了该代码，本文件也用 GPLv3。
与原文的差别：阈值、抑制和稳态用数值求根精确满足（原文用梯度下降并留容差）；每个模型用新的一组合成气味（原文补偿实验共用一组）。

锁定的判定标准（正式运行前写定；新模型 50 个，100 种气味，噪声 1，C=10；
学习率先用另外 10 个模型为每种网络各选一个，正式运行不再改）：
 R1 同质网络 > 随机网络：配对差的 95% 自助法区间下限 > 0
 R2 按活动补偿（权重版、阈值版）各自 > 随机网络：两个区间下限都 > 0
 R3 补偿后“与同质网络一样好”：两个版本减同质的区间下限都 > -0.02（0.02 为研究者的选择）
 次要：C=1 时补偿版 > 同质网络（论文的附加说法）
 R1、R2、R3 全部成立才算通过；不通过则最多修正三轮，每轮记录。
用法: m0.py pilot | main
```

## `study3_mushroom_body/m1.py`

```text
NEXUS-FLY 研究三 M1：蘑菇体模型首次接入人工磁场强度信号，只调 KC 到输出的权重，不重连。
基准模型见 m0.py（Abdelrahman 2021；参数参考 GPLv3 代码）。

设定（工程假设，除非注明）
 信号  磁场强度 u 在 0..1；4 路人工输入，偏好 1/8,3/8,5/8,7/8，高斯调谐，宽 0.15；峰值 = 气味数据全部放电率的 95% 分位；
       噪声与气味输入同规则（Bhandawat 2007），并用同一换算尺度。旧气味测试时设备关闭，人工输入为 0。
 接线  比例 f 的 KC 各有一条随机气味连接被换成随机一路人工连接，权重不变，连接总数和单条强度都不变；f 之间嵌套，模型配对。
 场景  每次磁场试次都伴随一种中性背景气味（10 种，与旧气味不同，与奖惩无关），迫使模型使用磁场本身。
 流程  原网络学 100 种旧气味 -> 换接线 -> 稳态重新校准（10% 活动；补偿网络另让每个 KC 平均活动相同；不使用奖惩标签）-> 磁场学习。
 学习  与 M0 相同的规则和学习率；粗、细两个任务各自从旧气味学完后的权重开始。
 粗    u=0.25 / 0.75，各 10 背景 x 15 次训练，另 15 次测试。  细  8 级 (k+.5)/8，以中间为界，各 10 背景 x 4 次训练，另 4 次测试。
 先知  给出标签后，为每个 KC 选使两类活动区分度 |均值差|/(合并标准差+0.05) 最大的（换掉哪条，换成哪路），再取区分度最高的 f 个 KC。
 训练量  规则只减弱突触，所以曲线先升后降，没有真正的收敛。scan.py（16 个选择用模型）显示“学习率 x 倍”与“多练 x 轮、每轮新噪声”
       几乎等价（准确率相差不超过 0.02，峰值处不超过 0.003），合并为“总训练量 x 倍”，扫 1..128 倍。
       充分训练 = 选择用模型的峰值：补偿网络 16 倍，随机网络 8 倍，所有 f 相同；正式运行在新模型上评估，不再改。
 旧气味  磁场学习期间不复习（纯保持）。四个测点：接入前；接入后未训练；f=0 做同样训练；f>0 做同样训练。
       次要版本允许穿插复习：每个磁场试次配一个旧气味试次。
 指标    准确率（M0 的概率决策，C=10；0.50 随机，1.00 完美）和差值；另报“直接判定”（取输出较大者）的正确率。先知接法只作参照，不作分母。

判定标准 v2（2026-12-22，按审阅意见修改；v1 已锁定但从未正式运行。写定前看过预跑和 scan，都是种子 30000 起的模型）
 前提      充分训练时 f=0 准确率在 0.5±0.02 内；各 f 的峰值不在扫描范围的边缘，且充分训练档与该 f 的峰值相差 < 0.02。不满足则停止并报告。
 能学会    充分训练时准确率的 95% 区间下限 > 0.75（0.50 与 1.00 的中点，研究者的选择）；学不会：上限 < 0.75；其余为无法判定。
 假设 1    充分训练时 1% 学不会，且 30% 能学会。终止：1% 能学会（任务太简单）或 30% 学不会，都停止并先改任务。
 旧记忆    结构损失 = 未训练时 f=0 减 f>0；总损失 = 同样充分训练后 f=0 减 f>0；遗忘 = f=0 训练前减训练后。
           前两项区间上限 < 0.03 为没有明显损失，下限 > 0.03 为有损失。
           预跑提示：过度训练使权重整体变小，概率决策随之接近随机，直接判定受影响较小；所以假设 1 和旧记忆都另按直接判定核对一次（不改变判定）。
 主结论看补偿网络、粗辨别、原参数 100 个模型。随机网络为对照。
 稳健性    50 组参数（11 个参数各在 ±25% 内均匀抽取），每组 60 个模型，补偿网络，训练量固定 16 倍；假设 1 至少 40 组成立才算稳健。
 次要      细辨别（训练试次 320，粗辨别 300；各 f 的“能学会”做 Holm 校正）；最靠近边界的两级；粗学后直接测细（迁移）；没见过的背景；
           没有背景气味；额外增加连接；接入后不重新校准（frozen）；复习。
```

## `study3_mushroom_body/m2.py`

```text
NEXUS-FLY 研究三 M2：人工磁场输入的先知接法是否比随机接法好（门槛测试）。只调权重；模型、任务、学习规则与 M1（m1.py）相同。
范围（2026-12-22 批准）：只比 3% 和 8% 的 KC，两种接法各自练到峰值。补偿网络为主，随机网络为对照。M3 未获批准。

接法（被换掉的都是一条气味连接，权重不变，连接总数不变；接入后都重新校准）
 swap   随机 KC、随机换掉一条、随机通道（同 M1）      oracle 先知：用训练标签选区分度最高的 KC、换哪条、接哪路（同 M1 的 dprime）
 raw    另一种先知：区分度只看均值差，不除以标准差      kc / wire 只用先知选的 KC / 只用先知选的换法和通道，其余随机
 match  占比匹配：KC 和通道随机，但人工连接占该 KC 总输入权重的比例逐条匹配先知接法（从 200 个随机未用 KC 中取占比最接近的连接）
 info   信息匹配：占比逐条匹配随机接法，在占比最接近的 200 个候选连接中用训练标签挑区分度最高的
为什么加 match 和 info：先知会偏向占比大的连接（预跑：约 0.33-0.39，随机接法 0.19）。只比先知和随机，会把“选对信息”和“人工输入更强”混在一起。

训练量  扫 1..1024 倍。每种网络、接法、比例各自的峰值由 40 个选择用模型（种子 32000-32039）的平均曲线最大处决定，写入 peaks.json；
        主实验用新模型（50000-50099），不再改。
已看过的数据  M1 全部结果，包括 8% 时 oracle 0.888、swap 0.797（都是 16 倍）；M2 的选择用模型 32000-32039 上全部接法的曲线（含 match 几乎追平 oracle）。
        所以本判定是在看过预跑后写的；主实验和稳健性用全新种子。

判定（锁定；配对差，自助法 20000 次；两档比例做 Bonferroni 校正，所以都用 97.5% 区间）
 前提    f=0 在各训练量的准确率都在 0.5±0.02 内；swap 和 oracle 选定的峰值不在扫描边缘；主实验曲线最大值与选定峰值处相差 < 0.02。否则停止并报告。
 门槛    D = oracle 在自己峰值的准确率 - swap 在自己峰值的准确率。
         区间下限 > 0.05：有改进空间；上限 < 0.05：提升不足；其余：无法判定。（规格只写“提升不到 0.05 就暂停”；取区间下限，与 M3 的“高出 0.05 以上”一致。）
         任一档“有改进空间”即过门槛，只对该档成立；两档都没有，则先按同一规则看 raw、match、info（换参照），再下结论。
 解释    （不改变门槛）占比作用 = match - swap；选择作用 = info - swap；超出占比 = oracle - match，都在各自峰值。
         前两项下限 > 0 为有作用。超出占比：下限 > 0 为“选择有额外好处”；整个区间在 ±0.05 内为“提升基本可由占比解释”。两者可以同时成立。
 旧记忆  各自峰值处 swap 减 oracle 的旧气味准确率，上限 < 0.03 为没有明显额外损失；另报未训练时的差和相同训练量的差。
 稳健性  50 组参数（与 M1 同样抽取的 50 组），每组 60 个新模型，补偿网络。每组内两折交叉：用一半模型选峰值，在另一半上评估，再对调。
         门槛在某档的 50 组中至少 40 组“有改进空间”，该档才算稳健；match 解释同样报告组数。
 次要    相同训练量（1、16 倍）的差；直接判定；细辨别（用粗辨别选的接线，重新训练，取自己的峰值；及最靠近边界两级）；粗练后直接测细；新背景。只作描述。
用法: m2.py select 0 40 | peaks | main 0 100 | robust 0 50
```
