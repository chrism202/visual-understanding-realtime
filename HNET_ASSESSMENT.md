# Representation study · Hierarchical grouping and semantic transfer

[Abstract](README.md) · [Method](CUSTOM_ARCHITECTURE.md) · [Experimental protocol](RESEARCH.md)

## 1. Motivation

A region can contribute little to reconstruction error yet determine the answer to a visual query. A printed symbol may distinguish otherwise identical objects. An adjacent object may resolve a spatial reference. The relevant unit of compression therefore depends on the relation between the image and the query.

The representation study separates two operations. **Grouping** determines which local features share a coarse representation. **Refinement** determines which locations retain access to finer evidence during prediction. Conflating these operations would obscure whether a gain arose from a better representation or from processing more source pixels.

## 2. Relation to learned sequence hierarchies

[Hwang, Wang and Gu](https://arxiv.org/abs/2507.07955) introduce H-Net, a recursive sequence architecture in which a learned boundary mechanism controls the representations processed by an inner network. Fine-resolution residuals and confidence-weighted expansion connect the inner network to the original sequence. Their ablations identify smoothing as an important condition for stable training of discrete boundaries.

A spatial analogue requires an explicit neighbourhood structure. Two positions adjacent in raster order may lie on opposite sides of an image. Conversely, nearby locations in successive rows may participate in a single visual feature. The proposed hierarchy therefore groups cells by their two-dimensional support and retains source coordinates. The temporal axis remains causal. A current prediction never waits for a future chunk boundary.

| Evidence | Empirical scope | Implication |
| --- | --- | --- |
| [H-Net, Fig. 6 and Table 5](https://arxiv.org/abs/2507.07955) | The authors report comparable pre-decay perplexity with about 3.6 times less data in a genomic sequence experiment. The hierarchical variants have roughly twice the parameter count of their comparators. | Match training data and compute separately, and report parameter counts. |
| [VLVLM, §5 and Appendix A](https://arxiv.org/abs/2612.06803) | Learned grouping after the encoder matched fixed pooling’s score retention with about 166,000 versus 665,000 fine-tuning examples. Earlier insertion into the pretrained encoder degraded performance in preliminary experiments. | Measure the effects of router placement and inherited pretraining independently. |
| [DC-DiT, §3–4](https://arxiv.org/abs/2603.06351) | Adaptive two-dimensional grouping and expansion reduced inference FLOPs by up to 36.8% in image generation. | Evaluate spatial support, retained residuals and realized latency in recognition. |
| [Hiera](https://arxiv.org/abs/2306.00989) | A regular multiscale representation with masked pretraining performs well on image and video tasks. | Use a fixed hierarchy as a competitive control. |

These results concern different modalities, supervision regimes and endpoints. They motivate a sample-efficiency experiment. They provide no transferable numerical estimate of the data required for streaming recognition.

## 3. Spatial grouping operator

Let $F^{(l)}_i$ be the feature at cell $i$ of level $l$, with source coordinates $p_i$. In the proposed local implementation, each cell can assign mass to a bounded neighbourhood of parent anchors $\mathcal{N}(i)$. The parent grid and maximum number of assignments are fixed for each experimental budget. The conditional component of the assignment score shares the query representation used by the refinement head.

$$
A^{(l)}_{ij}(q)=
\frac{\exp b_\theta(F^{(l)}_i,p_i-p_j,q)}
{\sum_{k\in\mathcal{N}(i)}\exp b_\theta(F^{(l)}_i,p_i-p_k,q)}
\quad j\in\mathcal{N}(i).
$$

Assignments outside the neighbourhood are zero. Each parent receives a normalized sum of the assigned features. A residual retains the component of each child unexplained by expansion from the parents.

$$
C_j=\frac{\sum_i A_{ij}F_i}{\epsilon+\sum_i A_{ij}},
\qquad
B_i=\sum_j A_{ij}C_j,
\qquad
R_i=F_i-B_i.
$$

The expressions assume a common channel dimension. Learned projections can align widths between stages. The model passes $C$ to the semantic core and exposes $R$ to selected refinements. A second stage repeats this operation on the first set of parent features. The ablation with fixed assignments uses regular pooling over equivalent supports. The query-independent control replaces the query vector with a shared constant.

The discovery branch reads the original local features and a query-independent summary computed before conditional grouping. It can therefore generate candidates even when the current query produces poor assignments. For simultaneous requests, the local encoder and discovery branch run once. The experiment charges each distinct conditional grouping to its query and measures scaling with query count.

## 4. Intervention and identifiability

The [paired-query objective](CUSTOM_ARCHITECTURE.md) compares two predictions while holding candidate identities and coordinates fixed. In the detail condition, the head receives the local residual and the aligned crop features. In the merge condition, the head receives the parent expansion with that region’s residual and crop contribution masked. A learned missing-feature embedding marks the intervention. Training includes random masks so that a missing crop does not become a proxy for target absence.

A second intervention masks only the residual while preserving the crop. A third masks only the crop. If the effect is confined to crop removal, the evidence favours selective inspection over a claim about learned internal grouping. Gradients from grounding train the assignments, while detached intervention targets supervise region ranking. The score difference measures sensitivity to the specified intervention, which may include context encoded in neighbouring cells.

Three controls test whether the learned ranking reflects semantic relevance.

1. **Referent substitution.** Exchange a distinguishing attribute or reference object while holding the image fixed. Test whether the ranking moves toward the newly relevant support.
2. **Paraphrase invariance.** Rephrase the query without changing its referent. Measure the stability of the selected regions and the final localization.
3. **Spatial intervention.** Exchange two otherwise comparable objects in the scene. Evaluate whether predictions follow the annotated spatial relation.

Report ranking agreement on held-out interventions, target retention after each stage, and first-correct response times. Evaluate by apparent object size and query family. Independent annotations on a subset of pairs check whether the reference model’s preferred regions agree with the actual evidence.

## 5. Sample efficiency

Use nested 10%, 25%, 50% and 100% subsets of a development corpus, grouped by capture session. Each architecture receives the same examples at a given fraction. The evaluation split remains fixed. Compare fixed pooling, late grouping after the encoder, early grouping and two-stage grouping under identical grounding supervision.

Estimate the training resources required to reach a common held-out recall at the specified deadline and false-alert rate. Record unique sessions, examples processed, annotation hours, total and trainable parameters, reference passes and accelerator-hours. If a variant never reaches the chosen threshold, report that outcome without extrapolating beyond the observed learning curve.

H-Net’s authors report that their dynamic implementation can train up to roughly twice as slowly as a uniform model. The proposed experiment consequently distinguishes statistical efficiency from elapsed training time. A reduction in annotation demand has value even when it leaves total compute unchanged.
