# Prior art for a custom streaming visual decision model

Literature review · 9 December 2026 · Architecture research, not an implementation or benchmark

**Learned-representation follow-up:** [HNET_ASSESSMENT.md](HNET_ASSESSMENT.md) adds Albert Gu and colleagues' H-Net, VLVLM, DC-DiT and relevant controls. This promotes learned hierarchical compression into the primary architecture experiments, with explicit data-efficiency tests. The original H-Net data-efficiency result is task-specific; visual follow-ups strengthen the rationale but do not establish our tiny-object/Pi contract.

## Finding

**There are close precedents for nearly every proposed component, and several precedents for combining them.** The initial proposal needs a narrower novelty claim. Learned foveation, jointly trained compute allocation, non-autoregressive visual-language judgments, temporal feature reuse and bounded streaming memory are established research directions. Simply combining these ideas is not enough to establish a new scientific contribution.

The strongest matches are:

- **VL-JEPA:** predict a query-conditioned semantic answer embedding, with text decoding optional.
- **AdaFocus V2 / Uni-AdaFocus:** learn where and how much visual computation to perform, with end-to-end training.
- **QueryDet / AutoFocus:** selectively spend high-resolution computation on small objects.
- **SkyAnchor:** language-guided small-object understanding in a live video stream, with semantic and tracking memory and an edge deployment.
- **Focus and Follow / FoveaVLA / FoAViS:** allocate visual resolution using task information, temporal attention or learned fixations.
- **GUI-JEPA:** score candidate actions directly in latent space, using lightweight parallel heads.

**I did not find a paper in this review demonstrating the complete requested contract:** autonomous visual-only discovery of a stationary golf ball at approximately 10 m, general-purpose zero-shot semantics, every-frame observation at 3–10 fps, and reliable sub-200-ms reactions on a Raspberry Pi. This is a bounded literature finding, not proof that no such system exists or that the requirement is feasible.

We should still build and train our own model. The research question should become: **can a compact causal architecture preserve first-sighting recall for tiny, unfamiliar targets while allocating computation under an actual hardware deadline?** That claim needs matched baselines, explicit failure accounting and experiments before it can be called novel or successful.

## Review method and evidence limits

This review follows the mechanisms in our proposed architecture, including their older foundations and close recent work. Primary arXiv abstracts and available full texts were read directly; method, evaluation and limitation sections were inspected for the most relevant papers. The accompanying [matrix](prior-art-matrix.csv) records the review depth, source URL, borrowable mechanism and limitation for each entry. The original [research report](RESEARCH.md) covers Jev documentation, open-vocabulary detectors, mobile VLMs and camera/hardware constraints.

Recent 2026 works below are identified as preprints where a reviewed venue is not established by the source. Their results are author-reported. No code was reproduced, no weights were tested, and no reported GPU result was converted into an assumed Raspberry Pi speed. This is an architectural survey, not a patent search or an exhaustive systematic review. Proprietary Jev internals remain unknown: similarity to a public architecture does not establish what Jev uses.

## 1. The closest semantic equivalent: VL-JEPA

[VL-JEPA: Joint Embedding Predictive Architecture for Vision-language](https://arxiv.org/abs/2512.10942), December 2025, revised February 2026, is the most consequential addition to the initial survey.

The model has a visual encoder, a predictor conditioned on visual features and the user's question, and a target-text encoder used to define the answer representation. Instead of generating an answer token by token, the predictor produces an **answer embedding**. A decoder can turn it into prose when needed. Alternatively, candidate answer embeddings can be compared directly, supporting open-vocabulary classification, retrieval and discriminative visual question answering.

This is more expressive than taking a standard CLIP image embedding and comparing it with class names: the predicted representation is conditioned on the question. It is also conceptually close to Jev's useful product behavior—answer a narrow question from shared evidence without first producing a long description—without implying that Jev uses this architecture.

**What we should borrow.** Train a small region-and-query interaction module to predict semantic evidence in a text-aligned space. Use parallel presence, attribute and event heads, with a separate geometry head. Avoid a language decoder in the time-critical path. Preserve the possibility of decoding explanations elsewhere, without making them a prerequisite for an alert. Compare this against plain region/text similarity to establish whether question conditioning earns its cost.

**What the paper does not establish.** Its reference model is described as 1.6B parameters. The reported implementation uses a frozen V-JEPA 2 ViT-L visual encoder, a substantial predictor and 256×256 visual input. It is not a tiny-object detector or a Pi deployment. Compressing a wide-angle view to 256 pixels can remove the golf ball before the semantic predictor sees it. An embedding similarity score also does not automatically become a calibrated probability of presence.

Two headline results need careful interpretation:

1. “50% fewer trainable parameters” is a matched-training comparison, not a claim of halving all inference cost or deployed memory.
2. “2.85× fewer decoding operations” is not a demonstrated 2.85× end-to-end speedup. In §4.6, the selective-decoding evaluation clusters the embedding sequence with temporal connectivity and chooses segment midpoints or pooled segment representations. That procedure can use later observations. It does not validate a strictly causal sub-200-ms decision policy. Its 0.35-Hz-versus-1-Hz comparison also operates on a very different timescale from our target.

Training details matter: the paper uses a contrastive objective with a learned target encoder and negative examples, rather than relying on unconstrained regression to a freely moving target representation. Its BASE and supervised fine-tuned variants must also be distinguished when discussing zero-shot evaluation. We should start by distilling or aligning to a suitable existing semantic space, then test whether a jointly learned target encoder helps; reproducing the paper's foundation-scale training is unnecessary for the first experiment.

## 2. The closest application-level system: SkyAnchor

[Memory-Augmented Multimodal Large Language Models for Small Object Understanding in Streaming Aerial Videos](https://arxiv.org/abs/2607.19857), July 2026 preprint, introduces the DroneEyes dataset and the SkyAnchor model. It is a serious comparator, not just loosely related aerial-vision work.

SkyAnchor combines a Qwen2.5-VL-3B backbone, a semantics-aware visual token router, a SAM2-based segmentation/tracking path, and two kinds of memory: persistent semantic anchors and recent tracking state. The expensive semantic path runs periodically; the tracking path updates between those calls. This is close to our intended combination of language-guided tiny-object recognition, selective processing and temporal evidence reuse.

**What we should borrow.** Separate memory for *what an object is* from memory for *where and how recently it was seen*. Evaluate a compact semantic-anchor representation and a small recent-evidence buffer. Preserve target-specific information when compressing visual tokens. Use the paper's same-data component ablations as a useful pattern for testing the router and memory independently.

**Why it does not solve our requirement.** The model is adapted on its aerial dataset, so its results do not demonstrate our untouched zero-shot application track. The paper includes visual-prompt functionality; a comparison for our task must use text-only task configuration and autonomous first-frame discovery, with no supplied target box or mask. Periodic semantic updates also leave open the crucial question of how quickly a new target can first be recognized between updates.

Its edge experiment in §V-F/Table VII uses a **Jetson AGX Orin with 64 GB memory**, not a Pi. The paper reports 1.9 fps for the base implementation, approximately 9 GB GPU memory after TensorRT optimization, and up to 5.8 fps after further optimizations and asynchronous scheduling. The stated approximately 172 ms per output is consistent with that throughput. It is not evidence of a 172-ms p95 response to a newly appearing target: asynchronous output interval, first-discovery delay and end-to-end latency are different measurements.

One implementation detail we should improve explicitly: the published algorithm shows a bounded recent tracking queue, but appends semantic anchors without an equally explicit fixed eviction limit. Our memory specification should bound both stores and measure degradation after long operation, revisits and eviction.

DroneEyes is useful as a supplementary small-object referring/segmentation benchmark. It is not a substitute for real golf-ball optics, and its labels include model-assisted annotation followed by review. Review a sample independently and do not use a teacher-generated benchmark as the only proof of teacher-distilled model quality.

## 3. Learned foveation and compute allocation already exist

### AdaFocus V2 and Uni-AdaFocus

[AdaFocus V2](https://arxiv.org/abs/2112.14238), CVPR 2022, uses a cheap global path to guide expensive patch processing. Its patch selection is differentiable, and the model can be trained end to end. [Uni-AdaFocus](https://arxiv.org/abs/2412.11228), the TPAMI journal extension, combines spatial, temporal and sample-wise allocation, including patch size/shape/location and reduced work for easier videos.

This directly overlaps the original “shared global path + learned allocator + expensive local path + early exit” proposal. Joint training and adaptive computation should be described as borrowed foundations, not our invention.

The practical lessons are unusually useful. AdaFocus V2 reports that a straightforward differentiable implementation trains poorly without auxiliary supervision, input diversity and selective stop-gradient. We should therefore supervise discovery and local features directly, randomize some training crops, and prevent the allocator from destabilizing the shared encoder where needed. “Jointly trained” need not mean every loss propagates through every module from the first iteration.

However, clip classification can discard uninformative frames or use information from a full clip. Our model must discover an unexpected object causally in the current frame. A policy that classifies an activity accurately after several seconds can still fail every first-sighting deadline. We must use causal training and measure discovery separately from classification of an already identified region.

### Foveation before encoding, with temporal feedback

The older foundations include [Recurrent Models of Visual Attention](https://arxiv.org/abs/1406.6247), 2014, and [Learning to Zoom](https://arxiv.org/abs/1809.03355), ECCV 2018. They establish learned glimpses and task-trained nonuniform sampling. More recent work makes the overlap with our proposal stronger:

- [Focus and Follow](https://arxiv.org/abs/2611.35694), November 2026 preprint, allocates patch density **before visual encoding**, using previous action-to-visual attention as a temporal prior while preserving full-image coverage. Its reported 2.6 ms is additional overhead, not the whole model's runtime. It is evaluated as a trained robot VLA, not as a Pi object recognizer.
- [FoveaVLA](https://arxiv.org/abs/2610.20064), October 2026 preprint, predicts where to take the next native-resolution crop alongside the robot's actions. It demonstrates a useful global-view-plus-original-resolution-crop pattern. Its RGB-D robot setup is outside our RGB-only evidence contract.
- [FoAViS](https://arxiv.org/abs/2610.41987), October 2026 preprint, combines log-polar foveation, 2D spatial memory and a fixation policy trained with task heads. Its abstract reports that learning the representation together with the fixation policy matters beyond merely supplying the learned scanpath later. This is relevant to our joint-versus-staged training ablation; it does not establish open-vocabulary edge performance.

**Our adaptation should use historical attention as a prior, never as the sole admission rule for new visual evidence.** Full-image coverage at coarse resolution is not full-resolution coverage. An unfamiliar ball outside the previous fixation can be absent from the coarse representation even though its pixels exist in the native image. A mandatory current-frame discovery path is therefore essential, and its own recall must be measured.

## 4. Tiny-object computation: QueryDet and AutoFocus

[QueryDet](https://arxiv.org/abs/2103.09136), CVPR 2022, predicts where small objects may occur and uses cascaded sparse computation on high-resolution feature maps. Here “query” means a spatial query, not a natural-language prompt. [AutoFocus](https://arxiv.org/abs/1812.01600), ICCV 2019, predicts promising small-object pixels and converts them into larger rectangular image regions for high-resolution processing.

These are close precedents for our high-resolution discovery and refinement path. They suggest learning the region proposal task separately from the final semantic judgment, training for high candidate recall, and retaining enough surrounding context to distinguish a ball from a white flower or glint. [SNIPER](https://arxiv.org/abs/1805.09300), NeurIPS 2018, supplies related ideas for training on context-bearing image chips at appropriate object scales.

There are two important limits:

1. **A coarse proposal cannot reliably recover an object whose evidence disappeared during downsampling.** A high-resolution shallow branch, or another measured discovery mechanism, is still required. Learned foveation does not repeal the sensor's information limit.
2. **Saved head operations are not saved total-system operations.** QueryDet operates on an existing feature pyramid; its sparse detection heads do not eliminate the feature extractor's cost. Its custom sparse GPU kernels also do not establish speed on ARM or an edge accelerator.

For the first implementation, compare fixed-shape, batched crop refinement with unstructured sparse processing. Regular tile shapes may fit deployment runtimes better, but this is a profiling hypothesis. Count image capture, resizing, proposal computation, tile extraction, transfers, refinement and merging in the budget. Ground-truth crops are acceptable for an offline diagnostic or teacher, never for deployed routing.

[MCUNetV2](https://arxiv.org/abs/2110.15352), NeurIPS 2021, adds an important deployment lesson: early high-resolution activations can dominate memory even when the parameter count is small. Its patch-based execution and receptive-field design reduce peak memory on microcontrollers. Borrow the activation accounting and scheduling ideas, while measuring duplicated work at tile boundaries; a microcontroller result is not evidence of our model's latency on a Pi.

The original optics calculation remains decisive: at 10 m, a 42.67-mm ball spans approximately 4.1 pixels in a 1920-pixel-wide, 90° view, and only 1.37 pixels after resizing the full frame to 640 pixels. Better processors cannot restore an identifying signal that the capture or resize discarded. Wider resolution, narrower FOV and high-resolution routing must be evaluated together.

## 5. Temporal reuse is valuable, but discovery needs its own path

[Deep Feature Flow](https://arxiv.org/abs/1611.07715), CVPR 2017, propagates expensive features from keyframes. [DeltaCNN](https://arxiv.org/abs/2203.03996), CVPR 2022, performs sparse updates from frame differences. [MotionDeltaCNN](https://arxiv.org/abs/2210.09887) extends this to moving cameras using alignment and buffer management. [Eventful Transformers](https://arxiv.org/abs/2308.13494), ICCV 2023, caches representations and updates selected changed tokens. These are precedents for our proposed “frame deltas” path; Eventful Transformers uses ordinary video rather than requiring an event camera.

The likely benefit is less repeated work in stable scenes. The risks are stale evidence, missed low-contrast changes, alignment failures and greater state memory. MotionDeltaCNN's DAVIS evaluation estimates homographies visually with OpenCV and selects sequences where that works reliably; it does not require an IMU in that experiment. Its result nevertheless should not be extrapolated to unrestricted handheld parallax, blur or 3-fps motion. We need measured fallback behavior when reuse becomes unreliable.

[MOTR](https://arxiv.org/abs/2105.03247), ECCV 2022, offers an especially useful design pattern: distinguish ongoing track queries from queries that discover new objects. For our model, give existing tracks efficient updates but reserve current-frame capacity for new candidates. This is borrowing a proven separation, not claiming a new tracking principle.

[StreamingVLM](https://arxiv.org/abs/2510.09608), ICLR 2026, and [StreamForest](https://arxiv.org/abs/2509.24871), NeurIPS 2025, address long-running video context with compact recent state and persistent/compressed history. They inform training/inference consistency and memory eviction. Their throughput on larger systems does not validate Pi execution or first-sighting tiny-object recall.

[FOCUS](https://arxiv.org/abs/2611.01438), November 2026 preprint, combines visual change gating and feedback from previous VLM attention to reduce expensive VLM calls. Its trigger is derived from images, so it is compatible in principle with the no-external-trigger rule. However, avoiding a call because a coarse image embedding barely changed can miss a stationary or newly visible tiny object. We should borrow the attention prior, then test any gate against an always-observing discovery branch.

## 6. Direct decisions, token compression and abstention

[GUI-JEPA](https://arxiv.org/abs/2610.36877), October 2026 preprint, transforms a screen representation into candidate-conditioned latents and scores actions in parallel without decoding text. This is a particularly close example of a trained, non-autoregressive visual decision model.

Its main limitation for our task is structural: candidate objects/actions come from a GUI **accessibility tree**, not solely from pixels. Our model would have to discover those candidates itself, and pay for that discovery. The paper also finds that a randomly initialized predictor can match one pretrained on screen dynamics. That is a reason to test whether a world-model pretraining stage helps our decisions, rather than assuming JEPA requires expensive temporal predictive pretraining. The reported results are also preliminary evidence for generalization: its limitations discuss design choices informed by the in-distribution test set.

[MDETR](https://arxiv.org/abs/2104.12763), ICCV 2021, already combines text-conditioned visual processing and direct object localization. Our proposal should therefore distinguish its new budget/discovery mechanism from the established idea of conditioning detection on text. Existing open-vocabulary detectors in the original survey remain essential practical baselines.

[TokenLearner](https://arxiv.org/abs/2106.11297), [DynamicViT](https://arxiv.org/abs/2106.02034), [FastV](https://arxiv.org/abs/2403.06764) and [LLaVA-Mini](https://arxiv.org/abs/2501.03895) show multiple ways to reduce visual tokens. LLaVA-Mini's important mechanism is to fuse visual information into question/text representations before aggressive visual-token compression. Its compact token count must not be mistaken for all visual knowledge living in that token alone, or for removal of the visual encoder's cost. For us, compression should follow evidence localization; otherwise a tiny but decisive object can be averaged away.

[V*](https://arxiv.org/abs/2312.14135), CVPR 2024, and [ZoomEye](https://arxiv.org/abs/2411.16044), EMNLP 2025, use high-resolution visual search and zooming to answer detailed questions. Their serial search is unlikely to be the first Pi runtime design, but they are useful teacher and evaluation patterns: can the model request the right crop, and does that crop actually contain enough evidence to answer?

Finally, [BranchyNet](https://arxiv.org/abs/1709.01686) establishes confidence-based early exit, while [SelectiveNet](https://arxiv.org/abs/1901.09192), ICML 2019, learns a reject option with a coverage constraint. Our initial “evidence sufficiency” proposal should explicitly separate three decisions:

- **Compute allocation:** will another refinement improve the answer enough to justify its cost?
- **Answer acceptance:** is the available answer reliable enough to emit, or should the model abstain?
- **Output deduplication:** has the same supported event already produced an alert?

These have different supervision and failure modes. A high classification score is not proof that no useful unseen evidence remains elsewhere. Rejecting everything must incur a coverage penalty, and calibration must be measured after quantization and on held-out data. Neither early-exit confidence nor selective prediction guarantees correctness under arbitrary distribution shift.

## 7. What should actually be new in our model?

| Proposed feature | Prior-art assessment | Consequence for our design |
|---|---|---|
| Parallel visual judgments without prose generation | Close precedents in VL-JEPA and GUI-JEPA | Borrow semantic prediction; establish regional grounding and calibrated outputs. |
| Learned global/local allocation with joint training | Direct precedents in AdaFocus and foveated vision | Do not claim the broad arrangement as novel. |
| Selective high-resolution tiny-object processing | Direct precedents in QueryDet and AutoFocus | Account for the full discovery cost and coarse-gate misses. |
| Temporal attention, persistent semantics and recent tracks | Close precedents in FoFo, SkyAnchor, MOTR and streaming models | Bound memory and retain autonomous discovery. |
| Confidence-based early exit or rejection | Established research | Separate stopping, accepting and deduplicating. |
| Reliable first discovery under a hardware deadline, while retaining zero-shot semantics | Not demonstrated for our full contract by the reviewed evidence | Main empirical research target; a new mechanism and controlled evidence are still required. |

The refined model should contain a shallow, high-resolution discovery path on **every supplied frame**; compact global features; a fixed-capacity region pool; query-conditioned semantic prediction; separate geometry and event heads; and bounded semantic/recent-evidence memory. A learned allocator can choose how to spend the remaining refinement budget. Hardware measurements constrain the permitted operations, not just an abstract FLOP penalty.

A more precise candidate contribution is a **discovery-preserving allocation objective**: penalize missed first appearances and late answers explicitly, while learning to reuse evidence and refine only the most useful regions. This is a proposed direction, not a claim that budgeted decision-making itself is new. The model must improve over fixed allocation and existing adaptive methods at matched supervision, false-alert rates and wall-clock budgets.

For clarity, the proposed optimization is conceptually:

`minimize semantic + localization + missed/late-event + stale-evidence losses`

`subject to measured latency, memory, false-alert and answer-coverage constraints.`

A training surrogate can approximate these constraints, but the deployed graph needs fixed bounds on refinements, candidates and memory. Clutter overflow is a visible failure mode, not permission to silently skip difficult frames. If a refinement path returns a correct answer after the deadline, it counts as late. If no answer arrives, the example remains in the denominator.

Novelty may ultimately lie in a specific discovery mechanism, training objective, hardware-aware implementation, or a rigorously demonstrated combination. We should not promise which one before the ablations. A valuable product need not require every component to be new, but a research claim needs to state exactly what changed and what that change explains.

## 8. The first experiments, informed by the literature

Use the existing E1–E6 [evaluation designs](eval-plan.csv), adding the following controls. These are lightweight architecture experiments; they do not replace the locked acceptance set or long negative-video validation.

| Experiment | Comparison | What would change our decision? |
|---|---|---|
| Optical/discovery ceiling | Thumbnail; full-resolution shallow proposals; fixed tiles; evaluator-supplied crops as a separately labeled oracle | If even the oracle crop is ambiguous, change capture before training a more complex router. If the oracle succeeds but automatic proposals fail, discovery is the bottleneck. |
| First-sighting allocation | Fixed tiling; QueryDet/AutoFocus-inspired proposals; AdaFocus-style learned allocation; our discovery-preserving allocator | Improvement in deadline recall for new tiny objects at matched compute and false alerts, including empty memory and targets outside the previous focus. |
| Semantic head | Region/text similarity; query-conditioned answer embeddings; small autoregressive VLM | Whether richer query conditioning improves absent-target, attribute and relational judgments enough to justify its runtime. |
| Memory and gating | Independent frames; track-only reuse; semantic/recent-state split; optional change gating | Whether savings persist under pans, parallax, cuts, target re-entry and stationary first-frame targets without increasing missed discoveries. |
| Training contribution | Matched teachers/data; staged versus joint training; allocator auxiliary losses; random-crop exploration; optional predictive pretraining | Whether the new architecture explains gains, rather than extra supervision, teacher exposure or a larger backbone. |
| Halting versus rejection | Fixed compute; confidence exit; learned compute-value estimate; explicit reject head | Better deadline accuracy at matched emitted coverage and false-alert rate; abstention and late output remain visible. |
| Hardware realization | Fixed tile shapes versus irregular sparsity; float versus deployed quantization; CPU versus accelerator | Whether claimed computation savings survive real transfers, memory traffic, operator fallback and thermal operation. |

For a first pilot, use a development subset of E1 with positives and matched hard negatives across several locations, then vary the apparent target diameter, blur, contrast and camera movement. Keep whole capture sessions together when splitting data. Synthetic downsampling is a controlled diagnostic, not equivalent to collecting a new lens/sensor configuration. Freeze design choices before running the separate 10-m acceptance set.

Report **recall within 200 ms and within 1 s**, false alerts per hour, answer coverage, new-object proposal recall, output age, dropped frames, peak memory and energy. For tiny boxes, include center error and pixel-size buckets alongside IoU. Use paired clip/session-level comparisons and uncertainty intervals; adjacent frames are not independent samples. A few minutes with no false alerts cannot substantiate a one-per-hour reliability target.

Measure both received-frame-to-action and physical-onset-to-action latency, sweeping sampling phase. At 3 fps, sampling delay alone can approach 333 ms. At 10 fps it can approach 100 ms, leaving roughly another 100 ms for capture completion, processing and action if the target is a 200-ms onset response. Sustaining 10 fps also requires adequate throughput; a 150-ms serial model cannot do that without backlog.

Supplementary public tests should probe mechanisms rather than become misleading acceptance substitutes: DroneEyes for tiny referring segmentation; V*Bench/HRBench for fine visual detail; COCO/VisDrone for small-object proposals; and online-video benchmarks for memory behavior. Review licensing, overlap and task protocol before training or evaluation. None directly certifies our golf, mall and conference requirements.

## Resulting decision

Continue with the custom build/train programme, but replace the broad novelty story with a testable contribution around **first-sighting discovery, semantic transfer and bounded causal computation**. Build the first single-frame prototype from established components, then train and test the new allocator and semantic interaction modules. Add memory only after discovery is strong enough to survive an empty state.

The literature makes the project more plausible as an engineering research programme, while making the novelty claim more demanding. It supports several mechanisms we can borrow; it does not yet establish that the complete Pi performance target is attainable.
