# Custom streaming visual judgment model

Primary research direction · 9 December 2026 · Proposed architecture, not yet implemented or benchmarked

## Intended deliverable

Build and train our own compact, causal visual model that consumes every supplied frame and emits structured, language-conditioned judgments without generating a descriptive sentence first. The model should discover new objects, maintain visual evidence across time and decide when the evidence supports an action, including a stationary golf ball around 10 m away.

Existing model families in RESEARCH.md have three roles: baselines, pretrained initialization and teachers for training supervision. The first research model will have its own architecture, training objectives, streaming state and inference implementation. Reusing pretrained weights can preserve broad visual-language knowledge while we train the new parts and subsequently adapt the shared network jointly. Training every weight from random initialization is an additional experiment with substantially greater data/compute needs; it is not necessary to build a novel architecture.

The central hypothesis is that **a compact model trained explicitly to preserve first-sighting tiny-object recall can allocate refinement and reuse evidence without sacrificing zero-shot semantic transfer or missing the hardware deadline**.

The completed [prior-art review](PRIOR_ART.md) substantially narrows the novelty claim. AdaFocus/Uni-AdaFocus already combine learned spatial allocation, joint training and adaptive computation; VL-JEPA predicts semantic answers without token-by-token decoding; QueryDet/AutoFocus selectively process small objects; SkyAnchor combines language-guided small-object understanding with streaming memory. Foveated vision, direct judgments and temporal reuse are foundations to borrow. The broad combination alone is not an established research contribution. We must identify a specific new discovery/allocation mechanism or training method and show its benefit against these precedents under the full evaluation contract.

**Primary architecture experiment: learned hierarchy.** The [H-Net assessment](HNET_ASSESSMENT.md) promotes learned, content-dependent spatial grouping and hierarchical compression into the main model shortlist. Compare one and two learned compression stages against a fixed multiscale hierarchy. Preserve fine-detail residual features and train the hierarchy for semantic/localization quality and first-sighting deadlines. H-Net, VLVLM and DC-DiT provide relevant foundations; applying learned chunking to vision is already prior art. We are testing whether a tiny-object-preserving, causal implementation provides better data efficiency and measured runtime for our contract.

## A concrete first architecture

Let I_t be the current image, M_(t-1) bounded state derived from previous images, and Q a configured set of natural-language queries. The model computes typed judgments Y_t, updates memory M_t and selects any additional visual refinement to perform. Query configuration describes what to look for; it does not announce when an event occurs.

```text
Current high-resolution image I_t
             |
  shared local features + learned spatial hierarchy
       /                    \
shallow dense detail      compact global semantic features
       \                    /
    learned region/compute allocator ← cached query embeddings
             |
   selected native-resolution evidence refinement
             |
   causal object memory + current visual evidence
             |
   query-conditioned semantic prediction + typed heads
             |
 presence • locations • attributes • events • evidence sufficiency
             |
 typed output + deterministic action threshold
```

**1. A shared spatial hierarchy.** Preserve early stride-2/4 detail features while computing a smaller global semantic representation. Keep the high-resolution stem shallow and quantization-friendly. A 5–20M-parameter detector/backbone envelope is a starting search range, not a hardware feasibility result. Feature-map size and operations at high resolution are more important than parameter count alone.

Make the compression between stages learnable in the H-Net-inspired variant: group local features using content/context, preserve source coordinates, and process compressed representations with a stronger inner core. Keep fine-resolution skip features available to localization and discovery heads. A fixed-pooling version and a post-encoder learned compressor are required controls. Use spatially aware grouping; a direct rasterized raw-pixel language model is not the first prototype. Temporal compression must never postpone a current-frame decision until a future chunk boundary.

**2. Learned allocation of refinement.** A small network ranks regions using current detail features, global context, query embeddings and previous visual state. It allocates a bounded number of refinement operations to uncertain/new objects and relevant evidence. Refinement consumes native-resolution pixels or sufficiently detailed features, with surrounding context. The initial implementation may use an internal crop operation; this is part of the model's inference graph and has no human-provided coordinates.

A mandatory current-frame dense path supplies discovery even with empty memory. The allocator may prioritize motion but cannot require it: a ball already stationary in the first frame must remain discoverable. Reserve capacity for new regions instead of letting existing tracks monopolize computation. Neither the dense path nor reserved slots guarantee recall; candidate-cap and clutter tests must expose failures.

**3. Query-conditioned judgments.** Encode the task descriptions once when they change, then condition compact heads on their embeddings and current visual/object features. Compare plain region/text similarity with a VL-JEPA-inspired predictor of query-conditioned answer embeddings. Keep geometry prediction explicit: a semantic embedding does not itself locate an object. Train heads to answer new descriptions and combinations. Outputs include independent presence judgments, multiple boxes or points, attributes and temporal event probabilities, with no-object/unknown states. A fixed set of output types does not require a fixed set of object classes.

Text embeddings alone will not reliably implement arbitrary relational questions. Include a small question-to-region/context interaction module, and evaluate its incremental benefit against simple region/text similarity. More complex requests may exceed the model's supported capability; report that boundary rather than treating all language-conditioned scores as equivalent.

**4. Bounded causal memory.** Maintain object slots containing visual features, locations, visibility and last-observed age. Following the useful distinction in SkyAnchor, separate persistent semantic identity from recent tracking evidence, and place explicit capacity/eviction limits on both. Following MOTR's discovery/tracking distinction, keep fresh candidate capacity separate from continuing tracks. Update state from the current frame using visual association and learned temporal aggregation. Predictive state may guide refinement; only current/recent evidence meeting the declared freshness rule can support a confirmed reaction. No future frames are available during inference. Train explicit resets, cuts, occlusion and startup with an already visible target.

**5. Evidence sufficiency and emission.** Jointly train judgments with a head estimating whether the available visual evidence supports a reliable answer at the current compute stage. Permit an early answer when evidence is sufficient, further refinement when useful, and abstention when it remains ambiguous. This head must be supervised and independently evaluated; it is not Jev's distribution-derived Choice confidence under a new name.

Separate the estimate of useful additional computation from the decision to accept an answer, and keep output deduplication separate from both. Early-exit and selective-prediction literature already covers related mechanisms. Train with coverage constraints and report missed/late events so rejecting everything cannot appear successful. Embedding similarity and classification confidence need empirical calibration; neither proves that discovery elsewhere in the image is complete.

Policy code turns the judgments into alerts. A neural network does not need to issue actuator commands to make this a custom visual decision architecture. The image-derived judgments supply all event evidence; policy code supplies stable thresholds and duplicate handling.

## What we would train

| Component | Initialization | Training contribution |
|---|---|---|
| Global visual semantics | Efficient pretrained image–text backbone where compatible | Preserve broad region/text generalization; adapt to our feature hierarchy |
| High-resolution detail branch | Reusable convolutional stem where compatible, new layers otherwise | Learn discovery under realistic tiny-object scale, blur and clutter |
| Spatial grouping and hierarchical compression | New routers/adapters around compatible pretrained features | Learn representation units under bounded token budgets; preserve rare detail and source geometry |
| Refinement allocator | New module | Learn where additional visual compute improves judgments, subject to measured budgets |
| Query/context interaction and typed heads | New modules | Learn prompt-conditioned presence, geometry, attributes, temporal predicates and unknown outputs |
| Temporal memory/update module | New module | Learn evidence reuse, visibility, association, novelty and scene-reset behavior |
| Sufficiency/early-exit module | New module | Learn decision quality versus additional computation; calibrate and validate separately |

The resulting deployed system should share computation and be trained as a coupled model. A first prototype can use staged training and explicit crop routing to make debugging tractable, then jointly optimize the compatible modules. Existing detectors need not remain in its runtime.

## Training programme

**Stage 1: establish broad semantic and spatial competence.** Use diverse licensed image–text, region-description and detection data. Distill stronger open-vocabulary detectors and visual-language teachers into the shared representation. Train on multiple candidates, absent queries, confusing alternatives and object descriptions. Human review is needed on ambiguous labels and a sample of pseudo-labels; teacher agreement is not truth.

Begin the hierarchy experiment with matched pretrained initialization and cached region-level teacher targets. Add masked feature prediction or cross-view consistency as controlled self-supervised objectives. Avoid relying only on pixel reconstruction: the loss can be dominated by background while neglecting a tiny relevant object. Measure learning curves on nested data subsets and against actual GPU-hours, including teacher generation, rather than importing H-Net's DNA sample-efficiency factor into the budget.

**Stage 2: preserve tiny visual evidence.** Train with real small-object examples, varying pixel diameters, contrast, compression, lens blur, partial occlusion and background confounders. Synthetic compositing/downsampling can expand coverage but needs real-camera validation. Supervise candidate recall before optimizing candidate count. Separately test whether refinement adds information beyond simply enlarging a crop.

**Stage 3: learn causal streaming behavior.** Train on short sequences sampled at varied cadences, including 3/5/10 fps, with randomized memory resets. Include targets present at startup, stationary targets, camera motion, appearance/disappearance, revisits and ambiguous events. Use current-frame visibility labels so temporal consistency does not reward continuing a false detection. Train event timing and missed-event penalties, not only clip-level labels.

**Stage 4: learn allocation and sufficient-evidence decisions.** Initially supervise the allocator using the improvement produced by additional region processing on training data. An exhaustive teacher pass can estimate useful refinement locations offline; inference must find them from pixels. Use differentiable/relaxed routing or staged policy training, then validate the discrete deployed routing. Borrow AdaFocus V2's lessons on auxiliary supervision, crop diversity and selective stop-gradient rather than assuming naive end-to-end optimization will work. Penalize missed first appearances and late answers explicitly; compare against ordinary task-loss-plus-compute training. Reinforcement learning is an optional tool if needed for the allocation problem; we do not know or need to assume Jev's proprietary RLCD algorithm.

A proposed objective is:

`L = L_region_text + L_geometry + L_judgments + L_temporal + L_first_sighting_deadline + L_acceptance + L_refinement_value + λ × measured_compute_surrogate`.

Each term needs explicit normalization/weights in the implementation specification. Use proper scoring losses for judgments, box/objectness losses for localization and visibility-aware temporal losses. The compute surrogate comes from profiled operators/subgraphs on the intended hardware. Validate actual end-to-end latency: a FLOP penalty alone does not enforce a wall-clock deadline. Limit expensive routing options architecturally so worst-case work is bounded, and expose overflow/abstention.

**Stage 5: joint refinement and deployment training.** Fine-tune the coupled modules on broad training data, apply quantization-aware training where necessary, and re-evaluate semantic transfer, tiny-object recall and calibration after conversion. Profile the whole graph, camera handling and host/accelerator transfers. A smaller weight file does not establish a faster pipeline.

Training occurs on suitable GPU infrastructure; the Raspberry Pi is the inference target. Data size and training budget cannot yet be estimated responsibly without choosing the backbone, the breadth of predicate coverage and the pilot learning curves. The first training run should be a bounded architecture experiment, not an immediate foundation-scale pretraining commitment.

Do not require a separate world-model pretraining stage initially. GUI-JEPA's predictor ablation and VL-JEPA's semantic-prediction formulation motivate testing simple aligned/distilled initialization first. If temporal predictive pretraining is added, compare it with matched data and training cost. The name JEPA does not by itself establish what pretraining our decision task needs.

## Preserve the zero-shot requirement

Training our model and providing zero-shot deployment are compatible: broad training teaches transferable visual/language capabilities, then new tasks are supplied through descriptions without task-specific weight updates.

Keep two explicit evaluation tracks:

- **Zero-shot transfer:** lock the model before the application test; hold out evaluation captures, locations, query compositions and a category subset from our task training. Record foundation-teacher exposure as unknown where applicable. Do not train or tune on the 10-m golf acceptance set.
- **Adapted ceiling:** deliberately use golf-specific or environment-specific training data to measure how much adaptation helps. Report this as a relaxation, never as the zero-shot result.

If golf-ball examples occur in broad pretraining, that does not invalidate ordinary zero-shot transfer, but it does prevent a claim that the category was never seen. Learning a particular person's name/face remains memory formation from previously observed evidence.

## Experiments that would justify the architecture

Compare the custom system against the original small-VLM and detector-cascade baselines on identical camera inputs, hardware and deadlines. The main success measure is an improved frontier of deadline recall, false alerts, energy and semantic generalization.

Required ablations:

1. Shared custom model versus separately trained cascade, with comparable training supervision and runtime budget.
2. Learned region allocation versus fixed tiling and fixed-count region proposals.
3. High-resolution detail branch versus thumbnail-only input.
4. Query-conditioned allocation versus query-independent allocation, including discovery of unrequested objects.
5. Causal memory versus independent frames; repeat with empty memory and scene cuts.
6. Learned sufficiency/early exit versus a fixed computation schedule at matched false-alert rates.
7. Joint training versus staged-only training, and float versus deployed quantization.
8. Held-out classes, descriptions and predicate compositions, so gains cannot be explained solely by learning the golf test.
9. First-sighting deadline loss versus ordinary task-loss/compute regularization, with targets outside previous focus and with no initialized tracks.
10. Fixed-shape refinement tiles versus irregular sparse kernels on the actual deployment runtime; include backbone, proposal, transfer and memory costs.
11. Fixed hierarchy versus one-/two-stage learned grouping, with the same initialization, data and supervision; isolate fine-detail residual and discovery-preservation losses.
12. Data-efficiency curves at fixed quality/false-alert targets, compared under both equal examples and equal GPU-hours. Distinguish unique source sessions, examples processed, teacher costs and backbone pretraining inherited from checkpoints.

VL-JEPA-style semantic prediction, AdaFocus-style allocation and QueryDet/AutoFocus-style discovery should be explicit component comparators. SkyAnchor supplies a larger-edge system comparator where compatible checkpoints and a text-only autonomous protocol are available. Compare output intervals, first-discovery delay and end-to-end response latency separately. The VL-JEPA selective-decoding result uses sequence clustering and is not a causal deadline baseline without modification.

A meaningful research result would show that we preserve new-object discovery and open-vocabulary judgments while reducing enough redundant computation to meet the measured hardware budget. If the custom model merely moves cost into an uncounted crop generator, loses difficult objects, or relies on stale predictions, it fails.

## First deliverables

1. A model graph specification: tensor shapes, spatial strides, query representation, memory state, supported output types, bounded refinement choices and initial operator budget.
2. A trainable single-frame prototype: global/detail branches, automatic region selection and parallel presence/geometry heads. Validate category and region transfer before adding temporal state.
3. A causal streaming version with reset/visibility behavior and a reproducible training pipeline.
4. An evaluation report comparing the new model and ablations against baselines on the existing E1–E6 designs.
5. Quantized deployment and end-to-end camera measurements on Pi, accelerated Pi and the larger-edge reference.

Optical characterization and baseline runs accompany these deliverables. They determine whether the training signal and camera evidence support the target; they do not replace the custom-model research objective.
