# Experimental protocol · Generalization under response deadlines

[Abstract](README.md) · [Method](CUSTOM_ARCHITECTURE.md) · [Cohorts](eval-plan.csv) · [Measurement fields](evaluation-contract.json)

## 1. Estimand

The primary comparison estimates the change in the fraction of targets from held-out categories localized within 200 ms of first visibility at 10 fps. The proposed model and a matched fixed-hierarchy baseline receive identical video streams and queries. Each method uses an operating point selected on development data to satisfy a common false-alert constraint. The comparison includes every eligible target appearance, including those missed entirely.

For a distribution split $s$, let $C_s$ denote its categories and $I_c$ the appearances of category $c$. Let $a_i$ be the annotated onset time of appearance $i$ and $T_i$ the emission time of its first correct, visually supported localization. Unmatched appearances have $T_i=+\infty$. The primary statistic is

$$
R_s(d)=\frac{1}{|C_s|}\sum_{c\in C_s}
\frac{1}{|I_c|}\sum_{i\in I_c}\mathbf{1}\{T_i-a_i\leq d\}.
$$

Macro-averaging assigns equal weight to categories. For method $m$, define the transfer gap $G_m(d)=R_{m,\mathrm{familiar}}(d)-R_{m,\mathrm{held\ out}}(d)$. The primary contrast is the proposed model’s held-out $R(200\,\mathrm{ms})$ minus the baseline’s. A smaller gap can arise from worse familiar-category performance. Report both component scores and their difference.

The deadline sweep spans 50, 100, 150, 200, 300, 500 and 1,000 ms. A gain at short deadlines that disappears by one second suggests earlier recognition. A gain at both horizons suggests a change in recognition coverage as well. The study reports the curves separately for each distribution shift.

## 2. Primary cohort and split construction

The proposed **E2 streaming cohort** extends the 400-image open-vocabulary pilot. Each item is a ten-second sequence with one designated reference image. The image supports static grounding comparisons. The sequence provides onset and emission times for the same scene. Both views belong to the same split. All sample counts are design targets.

| Stratum | Positive clips | Assignment |
| --- | ---: | --- |
| Familiar categories | 80 | Four appearances per category across 20 categories represented in task training |
| Held-out categories | 80 | Four appearances per category across 20 categories excluded from task training and model selection |
| Held-out compositions | 80 | Familiar attributes and relations paired in combinations excluded from training |
| Environmental shift | 80 | Familiar targets captured at held-out sites under changed visual conditions |
| Absent or ambiguous queries | 80 | Twenty per stratum, with plausible distractors and no unambiguous match |

Use the first two rows for the primary contrast and transfer gap. The composition and environment rows isolate additional sources of error. Balance target size, exposure, clutter and duration across strata where feasible. Publish their empirical distributions with the eventual results. Use independent capture sessions for training, development and evaluation. Only the environmental shift intentionally changes the site distribution. Group all replays, paraphrases, crops and frames derived from a capture under its source identifier.

The primary protocol freezes model weights, prompts, thresholds and association rules before evaluation. A category holdout excludes aliases and category-specific pseudo-labels from task training. Exposure in inherited foundation checkpoints may be unknown. Zero-shot transfer here concerns adaptation to the evaluation task. Generic calibration, local calibration and category-specific fine-tuning are distinct reporting tracks.

Each positive sequence contains one primary appearance with a visible onset after the stream begins. The query is available before onset. Additional queries over the same scene assess paraphrase stability and sensitivity to changed referents. Those replays remain paired in analysis. Startup with an already visible target, midstream query changes and reacquisition after occlusion form separate diagnostic conditions.

## 3. Measurement and matching

### 3.1 Causal replay

Use a higher-rate source to annotate the first visible instant and generate 3, 5 and 10 fps schedules at offsets of zero, one quarter, one half and three quarters of a frame interval. Each model receives only the frames scheduled so far, paced in real time. Acquisition timestamps and output timestamps use a common monotonic timebase. The primary 10 fps comparison averages over the same prespecified phase offsets for each appearance before averaging across categories. Phase variants share one statistical unit.

The evaluator records physical onset, exposure, frame receipt, inference start and end, and alert emission. The model receives no onset labels, measured distances, external triggers, user-selected crops or future frames. A confirmed alert requires a source frame with current visual evidence. A prediction extrapolated from memory does not establish a new observation.

For startup trials, measure from the first exposure. For query changes, measure from query availability and include encoding time. A static reference image supports accuracy measurement only. The [sampling analysis](SUPPLEMENT.md) derives the latency floor for each cadence.

### 3.2 Scoring and operating point

A correct localization must match the requested category and any required attributes or relations. Match predictions to visible instances in the evidence frame by one-to-one assignment, maximizing intersection over union (IoU) among semantically valid pairs. The primary spatial criterion is IoU ≥ 0.5. Reject alerts emitted before onset or supported only by an earlier appearance. Report centre and size errors separately for very small boxes. The first qualifying emission determines $T_i$.

Wrong alerts count even if a later prediction is correct. An abstention, drop, late answer or missed observation cannot improve deadline recall. Report coverage, false alerts per hour and the distribution of delays for correct outputs alongside $R_s(d)$. For clips with no sampled evidence, retain the miss in the primary denominator and report a secondary result conditioned on at least one visible sample.

Choose the threshold with the highest development recall subject to at most one false-alert episode per hour on independent negative streams. Merge repeated unmatched alerts for the same query and associated region within one second. Freeze the association and suppression rules across methods. Report the achieved test rate and confidence interval with the primary contrast. A method exceeding the constraint fails the operating-point comparison even if its recall is higher.

The 80 absent or ambiguous clips provide at most 13 minutes 20 seconds of negative footage. Only unambiguous negative intervals contribute to the false-alert denominator. Ambiguous cases assess abstention separately. Separate development and test streams of representative negatives are necessary for any claim about hourly rates. The [supplement](SUPPLEMENT.md) gives the observation-time calculation. If this exposure is insufficient, report an exploratory curve with uncertainty and leave compliance unresolved.

## 4. Baselines and ablations

The primary baseline uses the same local encoder, prediction heads, memory and training annotations with regular pooling, objectness-based selection and conventional grounding supervision. A second baseline retains learned selection with the paired loss disabled. External comparisons include an open-vocabulary detector, exhaustive image slicing, and a compact vision–language model using a fixed response format. Report these separately when training exposure or output capabilities differ.

| Comparison | Variable isolated | Diagnostic outcome |
| --- | --- | --- |
| H1 · Full method vs. no pairwise term | Query-specific supervision | Held-out recall and agreement with the reference ordering of regions |
| H1 · Correct vs. shuffled pair assignments | Coupling between text and spatial evidence | Change in ranking when only the distinguishing phrase changes |
| H2 · Zero, partial and full reservation of independent slots | Dependence on query and memory priors | First appearances outside the prior focus, existing-track recall and recovery after cuts |
| H3 · Early vs. uniform weighting of the same samples | Timing of the training signal | Difference between short- and long-deadline recall |
| Fixed vs. one or two learned stages | Effect of hierarchy depth | Transfer, candidate retention, compute and memory at matched output counts |
| Direct region similarity vs. contextual prediction | Semantic interaction | Relational accuracy at fixed proposals |

Run comparisons at fixed refinement counts of 4, 8 and 16, then compare operating points at matched measured latency. The allocation sweep reserves 0%, 25%, 50% or 100% of the slots for independent discovery. The main configuration and allocation fraction are selected on development sessions. Equal token counts can imply different runtime costs. Report the number of regions proposed, selected and rejected, including overflow. An exhaustive search and ground-truth crops estimate separate discovery and recognition limits. Ground-truth crops remain diagnostic.

Each comparison uses the same execution environment, input schedule, preprocessing and query availability. Record time spent computing teacher targets and fitting the router. Repeat the principal training comparison with equal GPU-hours. The [representation study](HNET_ASSESSMENT.md) specifies the additional learning-curve analysis.

## 5. Uncertainty and interpretation

The primary analysis reports a paired difference in macro recall with a 95% interval. Resample categories and independent recording sessions while retaining paired methods, query variants and phase offsets. If sessions span categories, use a crossed cluster bootstrap with independent category and session weights. Report variation across training seeds separately. Four positive sequences per category provide a pilot estimate with limited precision. The pilot informs the sample size of a subsequent confirmatory study.

The primary contrast and the 200 ms deadline are specified before inspection of test outcomes. Other deadlines, subgroup estimates and application studies are exploratory. A claim of improved generalization requires a held-out gain under the false-alert constraint. A mechanistic claim about paired supervision additionally requires an advantage over the corresponding ablation and loss of that advantage under shuffled assignments.

## 6. Secondary studies

The [cohort table](eval-plan.csv) specifies five additional pilots. E1 varies apparent object size to identify failures before semantic scoring. E3 distinguishes actions from visually similar non-events and measures response relative to the first discriminating observation. E4 evaluates visually acquired identity associations in consenting participants, with wrong-name errors separated from abstentions. E5 evaluates shopping queries against visible product attributes and source text. E6 measures sustained execution across platforms.

Temporal action recognition and identity recall require different evidence from single-object localization. Their results remain separate from the primary endpoint. Device comparisons are reported in the [supplementary deployment protocol](SUPPLEMENT.md).
