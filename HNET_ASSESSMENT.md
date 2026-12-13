# H-Net and learned visual hierarchies

Assessment and proposed architecture revision · 9 December 2026

## Recommendation

**Make H-Net-inspired learned hierarchical compression a primary architecture experiment.** The experiment lets the model learn how to group visual evidence and how much computation to spend at each level. It is directly relevant to both our training-efficiency objective and our streaming inference budget.

The original H-Net paper is [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955), by Sukjun Hwang, Brandon Wang and **Albert Gu**, July 2025. Its ideas have already reached visual generation and visual-language understanding. Those extensions strengthen the case for a visual hierarchy while narrowing any claim that transferring H-Net to vision would itself be new.

The promising hypothesis is **task-relevant hierarchical compression that retains tiny-object evidence and supports immediate, causal decisions**. No reviewed result establishes the complete Raspberry Pi requirement, and no numerical training-cost saving should yet be placed in our project budget.

## What H-Net actually changes

A conventional tokenized language model uses a fixed preprocessing rule to decide its input units. H-Net learns content- and context-dependent boundaries jointly with the model. Its shallow outer network processes the fine-resolution stream, a learned router sends selected contextual representations into a larger inner network, and a decoder combines coarse results with fine-resolution residual features. The inner network can itself be another H-Net.

The important ingredients are:

1. **Learned segmentation:** adjacent contextual representations determine where another coarse unit is needed. The retained vectors already contain context; this is not simply discarding raw input samples.
2. **Recursive compression:** expensive reasoning happens over shorter sequences; successive levels can represent larger-scale structure.
3. **A fine-detail residual path:** lower-resolution reasoning does not have to carry every local detail by itself.
4. **Stable training of discrete choices:** smoothing, straight-through gradients, a compression-ratio loss, normalization and stage-specific optimization make the hierarchy trainable.
5. **Layer flexibility:** the architecture is distinct from Mamba. The paper favors Mamba-2 for efficient outer processing but permits Transformer, state-space or hybrid inner networks.

The novel ingredient to borrow is therefore not hierarchy alone—CNNs, U-Nets and hierarchical vision transformers already learn multiscale features—but **learning content-dependent representation units and jointly allocating capacity across those units**.

A small region can contribute to an edge, a round object, a golf ball, a putting scene and a shot event. However, these concepts emerge from relationships among pixels and across observations, not from an isolated pixel. They also overlap: spatial part/whole structure, material, identity and temporal events need not form one clean partition tree. Our model should allow cross-scale connections and overlapping object/query readouts rather than forcing every concept into a single exclusive chunk.

## What the efficiency evidence supports

| Evidence | Supported interpretation | What it does not establish |
|---|---|---|
| H-Net English experiments match underlying training data and approximate FLOPs per byte; two-stage models improve modeling and downstream results | Learned hierarchy can improve the quality obtained from a given data/compute allocation | A universal data-saving factor, or equivalent performance at identical parameter counts |
| H-Net §3.2/Figure 6 reports about **3.6× less training data** to reach comparable pre-decay DNA perplexity | Substantial sample-efficiency evidence on the HG38 sequence-modeling task | Fourfold cheaper visual pretraining, fourfold fewer labeled examples, or golf-ball recognition performance |
| H-Net §4 says the implementation can be **up to approximately 2× slower during training** than an isotropic model | Dynamic routing and sequence packing can offset arithmetic savings in wall-clock execution | A measured speedup on ARM, Pi accelerators or our inference workload |
| H-Net Appendix F adapts a pretrained Llama backbone, outperforming training from scratch on its restricted training budget but remaining below the teacher | Reusing pretrained knowledge is compatible with learning a new outer hierarchy | Cheap foundation training from raw data alone; the experiment still uses 189B bytes |

Parameter accounting matters. H-Net's “Large” and “XL” experiments are compute-matched labels, not promises of identical parameter counts. The HG38 table compares approximately 64–66M-parameter hierarchical models with 29–33M-parameter isotropic models. Compression can allow more model capacity for the available computation, which is part of the proposed benefit; it should not be misreported as a parameter-matched sample-efficiency result.

The original work evaluates English, Chinese, code and DNA. It does not directly demonstrate image/video pretraining gains. Its greater efficiency after sufficient training also does not imply it wins immediately in extremely small-data regimes. For our project, report separate learning curves against unique source data, total examples processed, GPU-hours and teacher-supervision cost.

## Direct visual precedents

### VLVLM: the closest evidence for visual-language data efficiency

[Learning Variable Length Visual Tokens for Efficient Vision Language Models](https://arxiv.org/abs/2612.06803), December 2026 preprint, introduces **VLVLM**. It inserts a lightweight boundary predictor **after the vision encoder**, pools variable-length groups of image representations, and trains the compressor with the multimodal model. It belongs to the same learned-segmentation direction, while using its own routing and training details rather than simply reproducing H-Net.

The authors report:

- At fourfold image-token compression, approximately **89% retention** of baseline performance on text-heavy benchmarks and **99% on general benchmarks**. These are relative benchmark-score retention figures, not detection recall or absolute accuracy.
- In §5, approximately **166.2K fine-tuning examples versus 665K** for a fixed-pooling baseline to reach comparable performance retention. This is a particularly relevant sample-efficiency result, but it is a fine-tuning comparison on pretrained components, not a fourfold reduction in total foundation-training data.
- Learned boundaries concentrate on informative regions, especially visual text. The model can use a fixed retained-token budget at inference through top-K boundary selection.

There are useful cautions for our implementation. The vision encoder is frozen during the reported multimodal training, so the original image-encoding cost remains. The authors report that inserting the router inside the pretrained encoder in early experiments degraded performance substantially. Thus, a drop-in learned compressor is a sensible low-cost pilot; moving routing earlier to save the encoder's computation is a distinct training experiment.

Its experiments are single-image VLM tasks, including OCR and documents, not continuous tiny-object discovery. Fourfold compression still loses some fine-detail benchmark performance. We must test the worst relevant small-object slices, not rely on an average score dominated by larger objects.

### DC-DiT: learned chunking before the expensive visual backbone

[DC-DiT: Adaptive Compute and Elastic Inference for Visual Generation via Dynamic Chunking](https://arxiv.org/abs/2603.06351), March 2026, revised May 2026, is a more direct visual adaptation of the encoder/router/inner-network/decoder pattern.

It processes a 2D latent grid with a narrow convolutional encoder, predicts locally informative representatives, runs the expensive diffusion Transformer over those representatives, and reconstructs the dense prediction through spatial smoothing, original coordinates and a fine-detail residual connection. Its reported results include up to 36.8% fewer inference FLOPs and improved FID in its generation comparisons. These are author-reported generation results, not detector accuracy or end-to-end Pi timings.

The strongest lessons are to preserve 2D geometry, keep the outer network cheap, retain residual detail, and train across the budgets used at inference. Its smoothing over retained representatives and variable-length GPU packing also have costs; copying them literally into an edge model may be inappropriate. It operates on an already encoded image latent grid, not millions of raw RGB samples, and its diffusion timesteps are not successive video frames.

### Other controls

[Hiera](https://arxiv.org/abs/2306.00989), ICML 2023, is a useful fixed-hierarchy visual baseline. It uses masked-autoencoding pretraining to learn strong visual representations with a simpler hierarchical architecture. Comparing only against a flat Transformer would risk crediting learned chunking for improvements obtainable from ordinary multiscale processing.

[dnaHNet](https://arxiv.org/abs/2602.10603), February 2026, revised April 2026, extends the original research with genomic pretraining and zero-shot biological tasks. Its abstract supports the continued development of learned hierarchies beyond text. It is not additional visual evidence; its full experimental claims were not independently assessed in this review.

## Proposed visual adaptation

```mermaid
flowchart TD
    F[Every incoming high-resolution frame] --> E[Cheap local feature encoder]
    E --> R[Learned spatial grouping and bounded routing]
    R --> C[Compressed multiscale semantic core]
    E --> D[Fine-detail discovery and localization path]
    C --> J[Query-conditioned judgments]
    D --> J
    M[Bounded state from earlier frames] --> C
    C --> U[Update object and event memory]
    U -. next frame .-> M
    J --> A[Presence, boxes, attributes and events]
```

This is our proposed adaptation, not an architecture already validated by H-Net.

**Spatial processing.** Start with a small, locality-preserving convolutional stem and fine-resolution features. Compare fixed pooling with learned grouping over 2D neighborhoods. Preserve coordinates and a mapping from each coarse unit back to its supporting fine features. Begin with one and two learned spatial compression stages. A raster scan can be a control, but should not silently impose arbitrary one-dimensional image boundaries as the preferred representation.

**Semantic processing.** Use a small shared core with region/query interaction and text-aligned answer embeddings, borrowing the direct-output idea from VL-JEPA. A small amount of attention can connect nonadjacent regions and support relationships. Keep object boxes, visibility and event judgments explicit. The hierarchy need not decode RGB or generate sentences at inference.

**Tiny-object protection.** Preserve the fine-detail residual and current-frame discovery path. Train candidate recall, localization and semantic evidence at several scales. Do not use reconstruction loss or “visual surprise” alone: grass texture and sensor noise can be surprising, while a smooth white ball can carry little image area but decisive task information. Randomize task descriptions and include a query-independent discovery objective so the hierarchy does not become a golf-specific compressor.

**Temporal processing.** Introduce a causal recurrent/state-space update over the compact object/evidence stream. Track state and compressed event history may have different timescales. Spatial processing can use the whole currently available frame; temporal processing cannot use future frames. An important event must be able to reach the output head immediately—it cannot wait for a multi-frame chunk to close. Every supplied frame still updates discovery or verification.

**Hardware budget.** Target a small set of fixed-capacity token/crop budgets, with bounded memory and explicit overflow. Top-K or bucketed routing is a deployment candidate, not a speed guarantee. Mamba is one mixer to test, not a compulsory dependency: use the fastest suitable supported kernels on each target. The dense outer stem, packing, transfers and residual activations must all be included in profiling.

Raw pixel sequences are not the sensible first implementation. A 1920×1080 frame has over two million spatial samples, or over twenty million per second at 10 fps. A learned local stem can preserve useful detail while creating manageable fine features. H-Net's principle of learning representations does not require avoiding all spatial inductive bias or preprocessing.

## Training without an immediate foundation-scale commitment

**First, run a controlled representation experiment.** Keep a pretrained visual stem/teacher and semantic alignment fixed across competitors. Compare: fixed multiscale pooling; one-stage learned grouping; two-stage learned grouping; and learned grouping plus the fine-detail protection objective. Include a VLVLM-style post-encoder compressor as a low-risk control. Use the same examples, augmentations, optimization budget and teacher outputs.

**Then train the useful new parts.** Train routing, projection, hierarchy, query interaction and typed heads. Distill region-level representations rather than only whole-image embeddings. Cache teacher outputs where possible and account for the cost of generating them. Fine-tune compatible backbone stages only after the router works; an insertion into a pretrained encoder can initially disrupt representations, as VLVLM's ablation illustrates.

**Add self-supervision and causal video.** Masked feature prediction, cross-view consistency and temporal prediction can exploit unlabeled images/video. Combine these with region/text alignment and localization; self-supervision alone does not attach arbitrary names or language descriptions to discovered visual factors. Avoid collapsing representations with appropriate teacher/contrastive or variance-preserving objectives. Keep video scenes sufficiently diverse rather than counting near-duplicate adjacent frames as independent information.

**Measure data efficiency directly.** Use nested, session-disjoint subsets such as 10%, 25%, 50% and 100% of a fixed pilot corpus. Compare target-quality attainment under both matched data and matched GPU-hours; record examples processed, unique sessions, trainable/total parameters and teacher cost. A cheap 10%/100% pilot can screen candidates before funding the full curve and multiple seeds. Use held-out location/category/composition tests and the untouched 10-m acceptance set. Any deliberate golf adaptation remains a separate relaxed track.

The relevant success is achieving the same deadline recall, false-alert rate, semantic transfer and coverage with fewer data or fewer GPU-hours. Better reconstruction, compression ratio or language perplexity alone is insufficient. Also require performance at the deployed quantization and p95/p99 timing: reducing average token count does not bound worst-case latency.

## Decision and remaining uncertainty

The evidence supports promoting learned hierarchy into the primary architecture shortlist. It offers a concrete mechanism for spending less computation on redundant information and potentially extracting more useful structure from training data. The visual follow-ups provide stronger support than analogy from language alone.

It does not justify promising a fourfold training-budget reduction. The important open experiment is whether learned compression preserves the rare, tiny visual evidence that drives our decisions while actually saving wall-clock work on the chosen hardware. Our first prototype should test that proposition directly, before committing to training a new visual foundation model from scratch.

Primary material reviewed: original H-Net full-text architecture/training/results/discussion and distillation appendix; its [official implementation README](https://github.com/goombalab/hnet); VLVLM full-text method, data-budget experiments and implementation discussion; DC-DiT full-text method and abstract results; Hiera and dnaHNet abstracts. No model code or benchmark was run.
