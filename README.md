# Query-conditioned visual compression for ultra-low-latency open-vocabulary recognition

**Research proposal** · [Related work](PRIOR_ART.md) · [Method](CUSTOM_ARCHITECTURE.md) · [Experimental protocol](RESEARCH.md) · [Supplementary analysis](SUPPLEMENT.md)

## Abstract

Open-vocabulary recognition allows a model to identify objects described at inference time. In a continuous visual stream, the model must also decide which observations merit further computation before the evidence disappears. A routing policy trained on familiar categories can suppress an unfamiliar object before the semantic model has an opportunity to identify it. This creates a potential source of generalization error that conventional image benchmarks cannot isolate.

We propose a causal vision–language model that learns **which visual distinctions must survive compression for a given query**. A query-independent branch preserves candidate regions from the current frame. A second branch allocates refinement using the query and prior visual observations. Training pairs different queries over the same scene and estimates how merging a region changes the error of a grounded prediction. The central hypothesis is that this supervision improves the time to first correct localization on unseen categories and compositions.

The primary endpoint is macro-averaged recall within **200 ms of first visibility** under a prespecified false-alert constraint. The study compares latency–recall curves across familiar categories, unseen categories, novel compositions and environmental shifts. The repository contains the proposed method, experimental protocol and reproducible analytical estimates. Model training and empirical evaluation remain pending.

## 1. Research problem

A model can achieve high recognition accuracy on individual images and still respond too late when an unfamiliar object enters a stream. Conversely, a fast tracker can maintain a previously identified object while missing a new one. Both cases motivate measuring the time at which a correct prediction first becomes available.

A particular difficulty arises when the feature that determines relevance changes with the query. Consider two visually similar containers on a shelf. “The blue container” depends on appearance. “The container to the left of the cup” also depends on a reference object that may lie outside the candidate crop. Aggressive compression can preserve enough evidence for one description while making the other unanswerable.

The research question is whether a model can learn this distinction from the effect of compression on its own predictions, and whether that ability transfers to unfamiliar descriptions under a short response deadline.

## 2. Proposed model

```mermaid
flowchart TD
    X[Current frame] --> F[Local visual features]
    F --> D[Query-independent discovery]
    F --> H[Learned spatial hierarchy]
    Q[Query embedding] --> R[Conditional region selection]
    Q --> H
    H --> R
    M[Prior visual state] --> R
    D --> U[Union of selected regions]
    R --> U
    U --> G[Grounded prediction]
    H --> G
    Q --> G
    X -->|Source pixels| G
    G --> Y[Presence, location and uncertainty]
    G --> N[State for the next frame]
```

**Figure 1.** Proposed inference graph. Every frame contributes candidates independently of prior tracks. The hierarchy provides spatial context, and a bounded set of selected regions retains access to source detail. Training uses additional comparisons between merged and unmerged representations.

The [model specification](CUSTOM_ARCHITECTURE.md) defines the routing rule, the training objective and the causal state update. The [representation study](HNET_ASSESSMENT.md) examines how learned grouping interacts with semantic transfer and first-observation latency.

## 3. Testable predictions

| Hypothesis | Controlled comparison | Evidence against the hypothesis |
| --- | --- | --- |
| H1. Query-dependent grouping preserves evidence for unseen descriptions. | Paired-query supervision versus the same model trained with ordinary grounding losses | Gains are limited to familiar categories or persist when the query assignments are shuffled. |
| H2. Independent discovery reduces the cost of an incorrect temporal prior. | Reserve a fraction of candidate slots for current-frame discovery at fixed total capacity | New-object recall is unchanged or the loss on existing objects outweighs the gain. |
| H3. Training for early correct localization improves the latency–generalization tradeoff. | Time-weighted supervision versus uniform frame weighting on identical clips | Faster responses occur only on familiar queries or require a higher false-alert rate. |

## 4. Evaluation

The [experimental protocol](RESEARCH.md) measures category transfer, compositional transfer and environmental shift separately. It traces errors through candidate generation, semantic discrimination and emission. A first-frame detection, a continuous track and a temporal event have distinct scoring rules.

The primary comparison holds the execution environment constant across methods. A secondary deployment study examines whether the observed tradeoffs persist on smaller devices. Sampling delay, optical resolution and sustained throughput enter that analysis as measurable constraints.

## Research materials

| Resource | Contents |
| --- | --- |
| [Related work](PRIOR_ART.md) · [38-paper evidence table](prior-art-matrix.csv) | Prior methods, comparable outcomes and unresolved questions |
| [Model specification](CUSTOM_ARCHITECTURE.md) · [Hierarchical representations](HNET_ASSESSMENT.md) | Formulation, training signals and ablations |
| [Evaluation design](eval-plan.csv) · [Measurement protocol](evaluation-contract.json) | Proposed cohorts, split definitions, timing fields and scoring conventions |
| [Supplementary analysis](SUPPLEMENT.md) | Sampling bounds, imaging geometry, uncertainty and reproduction instructions |
