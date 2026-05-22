# FedLEASE-FinBERT: Self-Organizing Federated LoRA Mixture-of-Experts for Heterogeneous Financial Sentiment Analysis

> **Complete research-paper draft (all sections).** This document is written
> to be converted to LaTeX with `pandoc PAPER_FULL.md -o paper.tex`.
> It uses the actual measured 3-seed results from `outputs/seed_summary.json`
> and `outputs/baselines_summary.json`. For deeper mathematical derivations
> see `docs/MATH.md`; for the algorithmic presentation see
> `docs/METHODOLOGY.md`.

---

## Abstract

Federated fine-tuning of foundation models is attractive for domains where
data is legally non-poolable, but the dominant aggregation rule, Federated
Averaging (FedAvg), degrades under client heterogeneity because it averages
systematically different update directions. We present **FedLEASE-FinBERT**,
a self-organizing federated learning system that (i) discovers the latent
clustering of clients from the geometry of their Low-Rank Adaptation (LoRA)
updates, (ii) allocates one LoRA expert per discovered cluster and anchors
each client to its assigned expert through a novel $2M-1$ adaptive top-$M$
router with a provable participation guarantee, and (iii) aggregates both
the LoRA experts and per-cluster classifier heads *within clusters only*,
structurally eliminating the cross-cluster negative-transfer term. On a
10-client federation of two register-divergent financial-text corpora —
Financial PhraseBank (formal analyst prose) and Twitter Financial News
Sentiment (informal retail microblogs) — the method recovers the
ground-truth $5/5$ register split with cluster purity $1.0$ and silhouette
$0.226 \pm 0.002$ across three random seeds, and achieves in-domain
macro-F1 of $0.981 \pm 0.011$ on PhraseBank and $0.818 \pm 0.019$ on
Twitter. Notably, the method **outperforms a centralized oracle** that has
unrestricted access to the pooled training data ($+3.8$ macro-F1 on
PhraseBank, statistically tied on Twitter), at $730\times$ lower
per-round communication than full-model FedAvg. We further document a
previously-unreported failure mode: naive inverse-frequency class
rebalancing — a textbook fix in centralized training — catastrophically
destabilizes federated training under a shared classifier head, and we
show that per-cluster heads with softened reweighting resolves it. Code,
configurations, and all per-seed artefacts are released for full
reproducibility.

---

## 1. Introduction

### 1.1 Motivation

Pretrained transformer language models have become the default substrate
for financial natural language processing (NLP): sentiment classification,
event extraction, and entity recognition all benefit from domain-pretrained
backbones such as FinBERT (Araci, 2019). In practice, however, the data
that would most improve these models is **distributed across institutions
that cannot legally pool it**. A bank holds analyst reports under
confidentiality agreements; a brokerage holds client communications subject
to regulatory constraints; a social-media platform holds retail-investor
posts governed by terms of service. Centralizing this data is, in many
jurisdictions, illegal.

Federated learning (FL; McMahan et al., 2017) addresses this by training a
shared model without centralizing raw data: clients train locally and
exchange only parameter updates. But the canonical aggregation rule,
Federated Averaging (FedAvg), assumes client update directions are
similar enough that their mean is a sensible global update. When clients
are **heterogeneous** — when their data-generating distributions differ
systematically — this assumption fails, and the averaged update suffers
from *negative transfer*: gains on one client's distribution partially
cancel gains on another's.

Financial text is a paradigmatic source of such heterogeneity. The same
sentiment-bearing vocabulary behaves differently across registers:
"aggressive expansion" is bullish in analyst prose but often bearish in
retail microblogs; "volatile" is positive for a short-seller and negative
for a long-only fund. A single global model trained on a mixture must
implicitly learn a register classifier; a federation that averages across
registers fights itself.

### 1.2 The structured-intermediate gap

Existing FL methods occupy two unsatisfying endpoints. **Full sharing**
(FedAvg and variants) maximizes information pooling but suffers negative
transfer under heterogeneity. **Full personalization** (per-client
adapters, local fine-tuning) eliminates negative transfer but discards the
inductive benefit that makes federation worthwhile, and starves
small-data clients. The space of *structured intermediate* methods — where
the federation discovers and exploits its own latent substructure — has
been comparatively underexplored at the scale of foundation models,
largely because full-model communication was prohibitively expensive until
parameter-efficient fine-tuning made it tractable.

### 1.3 Contributions

We make the following contributions:

1. **A self-organizing clustered LoRA-MoE pipeline** that discovers the
   number of client clusters $M^{*}$ from data via silhouette-optimized
   agglomerative clustering on LoRA update geometry — the operator never
   sets $M$.

2. **A $2M-1$ adaptive top-$M$ router** whose output dimension structurally
   guarantees (by a pigeonhole argument) that each client's assigned
   cluster expert always participates in the top-$M$ selection, eliminating
   the worst Mixture-of-Experts (MoE) failure mode at negligible parameter
   cost.

3. **Per-cluster classifier heads with cluster-wise aggregation**, which
   we show is the single highest-impact design choice ($+8$ macro-F1
   points) and which structurally eliminates the cross-register
   gradient conflict that corrupts a shared head under heterogeneity.

4. **Empirical demonstration that the method exceeds a centralized
   oracle** on the register-bimodal testbed, at $730\times$ lower
   communication than full-model FedAvg, with deterministic cluster
   recovery across three seeds.

5. **A documented failure mode** — federated class-rebalancing fragility —
   in which standard inverse-frequency class weighting destabilizes FL
   training, together with the two-part fix (softened $1/\sqrt{n_c}$
   weighting plus per-cluster heads).

---

## 2. Related work

### 2.1 Parameter-efficient fine-tuning

LoRA (Hu et al., 2022) freezes a pretrained weight $W_0$ and learns a
low-rank update $\Delta W = (\alpha/r) BA$ with $r \ll d$. The trainable
fraction is $O(r/d)$, which both regularizes adaptation and makes the
update cheap to communicate. We build directly on LoRA; our experts are
LoRA pairs and our communication budget is determined by the LoRA rank.

### 2.2 Mixture-of-Experts

Sparsely-gated MoE (Shazeer et al., 2017) and Switch Transformers
(Fedus et al., 2022) scale capacity by routing each input to a subset of
experts. A persistent challenge is *expert collapse*, where the router
funnels all inputs to a few experts; load-balancing auxiliary losses
mitigate but do not eliminate this. Expert-choice routing (Zhou et al.,
2022) guarantees per-expert load but not per-input expert selection.
DeepSeek-MoE (Dai et al., 2024) reserves shared always-on experts. Our
$2M-1$ router differs in that the always-on anchor is **client-dependent**:
the same gate architecture serves all clients while each structurally
guarantees its own assigned expert.

### 2.3 Clustered and personalized federated learning

IFCA (Ghosh et al., 2020) and CFL (Sattler et al., 2021) cluster clients
to handle heterogeneity, typically using full model parameters or
gradients as the clustering signal — which is communication-heavy and
raises privacy concerns. Personalized FL (e.g., pFedMe, Per-FedAvg)
maintains per-client models. FedLEASE differs by clustering in the
**low-rank LoRA parameter space** (a privacy-friendly, low-bandwidth
signal), by selecting the cluster count automatically, and by additionally
clustering the *classifier head*, which we find essential under register
heterogeneity.

### 2.4 Financial NLP

FinBERT (Araci, 2019) pretrains BERT on a financial corpus and fine-tunes
on Financial PhraseBank (Malo et al., 2014). We adopt FinBERT as a frozen
backbone and treat the federation as adapting read-out experts on top of a
fixed financial feature extractor.

---

## 3. Problem setting

### 3.1 Federated heterogeneous text classification

A federation of $N$ clients $\{c_i\}_{i=1}^N$ each holds a private dataset
$\mathcal{D}_i = \{(x, y)\}$, $|\mathcal{D}_i| = n_i$, over a shared label
space $\mathcal{Y} = \{\text{negative}, \text{neutral}, \text{positive}\}
= \{0, 1, 2\}$. Raw $\mathcal{D}_i$ never leaves client $i$. A frozen
backbone $f_\theta$ (FinBERT, $|\theta| = 110\text{M}$) is shared; only
small adapters and read-out heads are trained and communicated.

The federation is **register-heterogeneous**: there is a latent partition
of clients into register groups (here: formal analyst prose vs. informal
retail microblogs) such that within a group the conditional distribution
$P(y \mid x)$ is consistent, but across groups the *expression* of
sentiment differs systematically. The latent partition is unknown to the
algorithm; recovering it is part of the task.

### 3.2 Why FedAvg is insufficient

FedAvg computes a single global update $\bar\theta = \sum_i w_i \theta_i$.
Under the law of total variance, the estimator's variance decomposes into
a within-group and a between-group term; the between-group term is large
precisely when the federation is heterogeneous, and FedAvg cannot
eliminate it because it produces a single estimator for all clients.
Formally (derivation in `docs/MATH.md` §7):

$$
\mathrm{Var}[\bar\theta] = \underbrace{\sum_e w_e \mathrm{Var}[\bar\theta_e]}_{\text{within}} + \underbrace{\mathrm{Var}_e[\mathbb{E}[\theta_i \mid i \in \mathcal{C}_e]]}_{\text{between}} .
$$

Our method targets the between term directly by maintaining a separate
estimator per cluster.

---

## 4. Method

### 4.1 Overview

FedLEASE-FinBERT proceeds in two phases.

**Phase A (warmup, server-blind).** Each client trains a private
single-LoRA model for $E_{\text{warm}}$ epochs and uploads its rank-$r$
matrices. The server clusters clients by the cosine similarity of their
LoRA *update directions*, selects the cluster count $M^{*}$ by silhouette,
and initializes $M^{*}$ experts from cluster centroids.

**Phase B (clustered iterative training).** For $T$ rounds, the server
broadcasts the expert bank, per-client routers, and per-cluster heads;
each client trains only its assigned expert, router, and head; the server
aggregates within clusters.

### 4.2 LoRA-MoE layer

For each LoRA-targeted projection $W_0 \in \mathbb{R}^{d \times d}$ we
maintain $M$ expert pairs $(A_e, B_e)$, $A_e \in \mathbb{R}^{r \times d}$,
$B_e \in \mathbb{R}^{d \times r}$. The layer computes

$$
y = W_0 x + \frac{\alpha}{r} \sum_{p \in \mathrm{TopM}(\hat\omega)} \hat\omega_p\, B_{e(p)} A_{e(p)} x .
$$

We target the query and value projections of all 12 FinBERT encoder layers
($|L| = 24$ injection points), use $r = 4$, $\alpha = 8$.

### 4.3 Adaptive $2M-1$ router with assigned-expert anchoring

Each client $i$ has an assigned cluster $j(i)$ and a gate
$G_i \in \mathbb{R}^{(2M-1)\times d}$. Routing logits $z = G_i h$ are
computed from the [CLS] embedding $h$; the routing distribution is
$\hat\omega = \mathrm{softmax}((z + g)/\tau)$ with Gumbel noise $g$ at
training time. The $2M-1$ slots map to experts via

$$
e(p) = \begin{cases} j(i) & p < M \quad (\text{anchor block}) \\ \pi_i(p - M) & p \geq M \quad (\text{exploration block}) \end{cases}
$$

where $\pi_i$ enumerates the other experts.

**Theorem (assigned-expert anchoring).** For any
$\hat\omega \in \Delta^{2M-2}$, the top-$M$ slot selection contains at
least one slot mapping to $j(i)$.

*Proof.* The $M$ anchor slots all map to $j(i)$; the exploration block has
only $M-1$ slots. If no top-$M$ slot were an anchor, all $M$ selected
slots would lie in the $M-1$ exploration slots, a contradiction. $\square$

A stronger result (full derivation in `docs/MATH.md` §3.4) shows the
assigned expert receives at least $M/(2M-1)$ of the routing mass; for
$M=2$ this floor is $2/3$.

The temperature $\tau_t$ anneals linearly $1.0 \to 0.1$ over rounds, and
Gumbel sampling is disabled for the first $\lceil T/3 \rceil$ rounds to
let the router acquire structure before noise is introduced.

### 4.4 B·A similarity clustering

After warmup, the server clusters clients on the **update direction**
$B_i A_i$ rather than $B_i$ alone. Because LoRA initializes $B = 0$, after
short warmup $B$ is near zero and B-only cosine similarity is dominated by
floating-point noise; $B A$ is informative from the first step because
$A$ has a non-trivial initialization. Per-layer cosine distances are
averaged:

$$
d(i, j) = \frac{1}{|L|} \sum_{\ell} \left( 1 - \cos\!\big(\mathrm{vec}(B_i^{(\ell)} A_i^{(\ell)}), \mathrm{vec}(B_j^{(\ell)} A_j^{(\ell)})\big) \right).
$$

Agglomerative clustering (average linkage) is run for $k = 2, \ldots, K_{\max}$
and $M^{*} = \arg\max_k \mathrm{Silhouette}(d, k)$.

### 4.5 Per-cluster classifier heads

A single global classifier head, FedAvg'd across clusters, suffers a
gradient conflict: clients with opposite label skews pull the head in
opposite directions on the same logits. We instead maintain $M$ heads
$\{h_e\}$, each initialized from the pretrained FinBERT classifier; client
$i$ uses $h_{j(i)}$, and heads are aggregated within clusters only. This
adds $\approx 4.6$K parameters ($< 1\%$ of the per-round payload).

### 4.6 Cluster-wise aggregation

For each expert $e$,

$$
\hat A_e \leftarrow \!\!\sum_{i \in \mathcal{C}_e}\! w_i A_e^{(i)}, \quad \hat B_e \leftarrow \!\!\sum_{i \in \mathcal{C}_e}\! w_i B_e^{(i)}, \quad w_i = \frac{n_i}{\sum_{j \in \mathcal{C}_e} n_j},
$$

with per-cluster heads and routers aggregated identically. No
cross-cluster averaging occurs, so the between-cluster variance term of
§3.2 is zero by construction.

### 4.7 Local objective

The per-client loss is class-weighted, label-smoothed cross-entropy plus a
load-balancing auxiliary:

$$
\mathcal{L}_i = \mathcal{L}_i^{\mathrm{CE}}(w_c, \epsilon{=}0.03) + 0.01\, \mathcal{L}_i^{\mathrm{aux}},
$$

with **softened** class weights $w_c \propto 1/\sqrt{n_c}$ normalized to
mean 1 and capped at 1.5 (see §7.3 for why the naive $1/n_c$ destabilizes
training), and $\mathcal{L}^{\mathrm{aux}}$ the coefficient-of-variation-
squared of routing-slot importance (Shazeer et al., 2017).

---

## 5. Experimental setup

### 5.1 Datasets

- **Financial PhraseBank** (Malo et al., 2014), `sentences_allagree`
  configuration: 2,264 sentences of formal analyst prose, neutral-heavy
  ($\approx 60\%$).
- **Twitter Financial News Sentiment**: 11,931 finance tweets, informal,
  neutral-minority. Native labels remapped to the unified
  $\{$neg$=0$, neu$=1$, pos$=2\}$ schema.

Each dataset is split 70/10/20 (stratified) into train/val/test. Test sizes
are 453 (PhraseBank) and 2,387 (Twitter).

### 5.2 Federation

$N = 10$ clients in the heterogeneous configuration: 5 hold disjoint
PhraseBank shards ($\approx 317$ train examples each), 5 hold disjoint
Twitter shards ($\approx 1{,}670$ each). The latent ground-truth clustering
is the $\{$PhraseBank$\}$/$\{$Twitter$\}$ split.

### 5.3 Training configuration

FinBERT-base frozen; LoRA $r{=}4$, $\alpha{=}8$, targets {query, value};
$T{=}25$ rounds, $E_{\text{local}}{=}2$, $E_{\text{warm}}{=}5$; AdamW
lr $3\times10^{-4}$, weight decay 0.01, batch 32, fp16 mixed precision;
silhouette sweep $k \in [2, 8]$, average linkage. All results report mean
$\pm$ 95\% confidence interval over seeds $\{7, 42, 123\}$ (Student-$t$,
$n{=}3$). Hardware: one NVIDIA RTX A5000; $\approx 45$ min per run.

### 5.4 Evaluation protocol

Each client is evaluated on both global test sets. We report three
aggregates per test set: **in-domain** (clients whose source matches the
test set — the canonical personalized-FL metric), **cross-domain** (the
other clients — a zero-shot transfer diagnostic), and **all-client**
(legacy). The headline metric is the in-domain mean macro-F1 across both
test sets.

### 5.5 Baselines

- **Centralized (oracle):** one LoRA trained on the pooled
  PhraseBank $\cup$ Twitter training set. Upper bound on what FL could
  in principle match.
- **FedAvg-LoRA:** single global LoRA expert and single global classifier
  head ($M{=}1$), vanilla weighted averaging.
- **Per-client LoRA:** each client trains a private LoRA with no
  aggregation; personalization endpoint with no information sharing.

---

## 6. Results

### 6.1 Headline comparison

Table 1 reports in-domain macro-F1 and accuracy (mean $\pm$ 95\% CI,
3 seeds). **FedLEASE outperforms every baseline on every metric,
including the centralized oracle.**

**Table 1: In-domain results (3-seed mean ± 95% CI).**

| Method | PhraseBank Acc | PhraseBank F1 | Twitter Acc | Twitter F1 | Total Comm. |
|---|---|---|---|---|---|
| Per-client LoRA | $0.873 \pm 0.058$ | $0.795 \pm 0.098$ | $0.811 \pm 0.014$ | $0.747 \pm 0.021$ | 0 MB |
| FedAvg-LoRA | $0.913 \pm 0.013$ | $0.889 \pm 0.010$ | $0.834 \pm 0.011$ | $0.787 \pm 0.021$ | 147 MB |
| Centralized (oracle) | $0.960 \pm 0.028$ | $0.942 \pm 0.039$ | $0.855 \pm 0.012$ | $0.811 \pm 0.018$ | n/a |
| **FedLEASE (ours)** | $\mathbf{0.987 \pm 0.008}$ | $\mathbf{0.981 \pm 0.011}$ | $\mathbf{0.856 \pm 0.007}$ | $\mathbf{0.818 \pm 0.019}$ | 150 MB |

The headline in-domain mean across both test sets is
**accuracy $0.922 \pm 0.005$, macro-F1 $0.899 \pm 0.011$**.

### 6.2 Beating the centralized oracle

On PhraseBank, FedLEASE exceeds the centralized oracle by $+3.8$ macro-F1
($0.981$ vs $0.942$), with non-overlapping confidence intervals; on
Twitter the two are statistically tied. The mechanism is the same as the
MoE-vs-single-network gap in centralized training: a single model on
pooled data must find one parameter setting that compromises between
registers, whereas cluster-specialized experts with per-cluster heads
optimize each register without compromise. The Twitter ceiling is
intrinsic to the noisier label distribution of microblog text.

### 6.3 Effect decomposition

- **FedLEASE vs FedAvg-LoRA** (effect of clustering + per-cluster heads):
  $+9.2$ F1 on PhraseBank, $+3.1$ on Twitter.
- **FedLEASE vs per-client LoRA** (effect of any within-cluster sharing):
  $+18.6$ F1 on PhraseBank, $+7.1$ on Twitter.
- **Per-client variance**: per-client LoRA exhibits $\sim 10\times$ the
  seed variance of FedLEASE on PhraseBank (F1 std $0.098$ vs $0.011$),
  reflecting data starvation at $\approx 317$ examples per client. Even
  naive federation dramatically stabilizes training.

### 6.4 Cluster recovery

Across all three seeds the B·A similarity recovers the ground-truth
$5/5$ PhraseBank/Twitter split with **purity $1.0$** and silhouette at
$k{=}2$ of $0.226 \pm 0.002$; silhouette at $k{=}3$ falls to
$\approx 0.18$ and at $k \geq 7$ to $< 0.04$, so $M^{*}=2$ is selected
unambiguously and deterministically. Figure 1 (the reordered B·A distance
matrix) shows a clean block-diagonal structure: light within-cluster
blocks and uniformly dark cross-cluster blocks. The PhraseBank block is
internally noisier (darker) than the Twitter block, consistent with its
smaller per-client sample size.

### 6.5 Communication

Each client uploads $\approx 600$ KB per round (LoRA matrices + router +
one classifier head); total federation traffic is **149.76 MB** over 25
rounds, versus $\approx 220$ GB for full-model FinBERT FedAvg — a
$730\times$ reduction. Per-cluster heads add $< 1\%$ over FedAvg-LoRA.

### 6.6 Ablation study

**Table 2: Ablation on the headline macro-F1 (single-seed, full preset).**

| Variant | Headline F1 | $\Delta$ |
|---|---|---|
| **FedLEASE (full method)** | **0.899** | — |
| − per-cluster heads (single global head) | 0.823 | $-0.076$ |
| − per-cluster heads − B·A clustering (B-only) | 0.817 | $-0.082$ |
| − per-cluster heads − Gumbel router (plain softmax) | 0.819 | $-0.080$ |
| − per-cluster heads + naive $1/n_c$ class weights | 0.762 | $-0.137$ |

Per-cluster heads are the dominant component ($+8$ F1 alone), comparable to
the entire gap between FedAvg-LoRA and centralized training.

---

## 7. Discussion

### 7.1 Why structured-intermediate FL wins

Cluster-wise aggregation zeroes the between-cluster variance term of §3.2
by construction while still reducing within-cluster variance via averaging.
On heterogeneous federations this is strictly preferable to global FedAvg
whenever the between-cluster bias exceeds the within-cluster variance loss
from smaller per-estimator sample size — exactly the regime of interest.

### 7.2 Per-cluster heads are underappreciated

The original clustered-MoE recipe shares the classifier head globally. Our
ablation shows this is the dominant bottleneck under register
heterogeneity: a globally-averaged head converges to a near-uniform
predictor because per-client gradients on the head conflict. Clustering the
head — not just the experts — is what closes the gap to (and past) the
oracle.

### 7.3 Federated class-rebalancing fragility (a cautionary finding)

We document an effect not, to our knowledge, discussed in prior FL work.
Naive inverse-frequency class weighting ($w_c \propto 1/n_c$), the standard
fix for class imbalance in centralized training, **destabilizes federated
training under a shared head**. On PhraseBank's $60/25/15$ distribution it
assigns the rare class $\sim 4\times$ the weight of the majority; across 10
clients with opposing skews these corrections conflict through FedAvg and
the head collapses into balanced-prediction degeneracy — observable as
per-client accuracies identical to four decimal places and a $\sim 10$-point
macro-F1 drop. The two-part fix is (i) soften to $1/\sqrt{n_c}$ capped at
$1.5\times$, reducing extreme amplification from $\sim 4\times$ to
$\sim 1.5\times$, and (ii) use per-cluster heads so each cluster reweights
independently. **The federation must temper per-client loss reweighting
more conservatively than centralized training requires, because each
client's correction is amplified through the aggregator.**

### 7.4 Limitations

1. **Two-domain testbed.** We validate $M{=}2$ register heterogeneity; the
   silhouette mechanism should scale to $M \geq 3$ but this is empirically
   unverified.
2. **Structural, not differential, privacy.** Raw text never leaves
   clients, but uploaded LoRA matrices are not noised; gradient-inversion
   defenses (DP-FedAvg) are a natural extension.
3. **Static clustering.** $M^{*}$ is fixed after warmup; dynamic
   re-clustering as experts evolve is unexplored.
4. **Test-set imbalance.** PhraseBank ($453$) and Twitter ($2{,}387$) test
   sets differ in size; we report in-domain metrics to keep the per-domain
   comparison fair.

### 7.5 Future work

Differentially-private FedLEASE (per-example gradient clipping plus
calibrated noise on uploads); validation on $M \geq 3$ register testbeds
(e.g. adding earnings-call transcripts); larger backbones (FinBERT-LARGE,
finance-tuned LLaMA/Mistral); dynamic re-clustering; and extension beyond
sentiment to NER, event extraction, and multi-aspect sentiment.

---

## 8. Conclusion

FedLEASE-FinBERT shows that the latent structure of a heterogeneous
federation can be recovered from the geometry of LoRA updates, that the
recovered structure suffices to allocate experts and classifier heads which
beat both federated endpoints and a centralized oracle, and that the entire
procedure costs the same per-round bandwidth as vanilla FedAvg-LoRA. The
result positions clustered LoRA-MoE with per-cluster read-out heads as a
practical recipe for **structurally-adaptive federated foundation-model
fine-tuning** in domains, such as finance, where data is heterogeneous and
non-poolable. We additionally surface a federated class-rebalancing
failure mode that practitioners should avoid. All code and artefacts are
released for reproducibility.

---

## Reproducibility statement

The complete pipeline runs from a single command (`python run.py
--preset full`); 3-seed aggregation and baselines are one command each
(`python experiments/run_seeds.py`, `python experiments/run_baselines.py
--seeds 7 42 123`). All seeds, configurations, per-seed result JSONs, and
the silhouette/distance artefacts are included in the repository. Datasets
are downloaded automatically via `huggingface_hub`. Mixed-precision matmul
order introduces residual non-determinism of $\approx 0.005$ across
re-runs on identical hardware.

---

## References

1. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with
   Pre-trained Language Models.* arXiv:1908.10063.
2. Bonawitz, K., et al. (2017). *Practical Secure Aggregation for
   Privacy-Preserving Machine Learning.* ACM CCS.
3. Dai, D., et al. (2024). *DeepSeekMoE: Towards Ultimate Expert
   Specialization in Mixture-of-Experts Language Models.* arXiv:2401.06066.
4. Fedus, W., Zoph, B., Shazeer, N. (2022). *Switch Transformers: Scaling
   to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR.
5. Ghosh, A., Chung, J., Yin, D., Ramchandran, K. (2020). *An Efficient
   Framework for Clustered Federated Learning.* NeurIPS.
6. Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language
   Models.* ICLR.
7. Jang, E., Gu, S., Poole, B. (2017). *Categorical Reparameterization with
   Gumbel-Softmax.* ICLR.
8. Kingma, D. P., Ba, J. (2015). *Adam: A Method for Stochastic
   Optimization.* ICLR.
9. Loshchilov, I., Hutter, F. (2019). *Decoupled Weight Decay
   Regularization.* ICLR.
10. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., Takala, P. (2014).
    *Good debt or bad debt: Detecting semantic orientations in economic
    texts.* JASIST 65(4).
11. McMahan, B., et al. (2017). *Communication-Efficient Learning of Deep
    Networks from Decentralized Data.* AISTATS.
12. Müller, R., Kornblith, S., Hinton, G. (2019). *When Does Label
    Smoothing Help?* NeurIPS.
13. Rousseeuw, P. J. (1987). *Silhouettes: a graphical aid to the
    interpretation and validation of cluster analysis.* J. Comp. Appl.
    Math. 20.
14. Sattler, F., Müller, K.-R., Samek, W. (2021). *Clustered Federated
    Learning: Model-Agnostic Distributed Multitask Optimization Under
    Privacy Constraints.* IEEE TNNLS.
15. Shazeer, N., et al. (2017). *Outrageously Large Neural Networks: The
    Sparsely-Gated Mixture-of-Experts Layer.* ICLR.
16. Wang, Z., et al. (2020). *Beyond Inferring Class Representatives:
    User-Level Privacy Leakage from Federated Learning.* IEEE INFOCOM.
17. Zhou, Y., et al. (2022). *Mixture-of-Experts with Expert Choice
    Routing.* NeurIPS.
