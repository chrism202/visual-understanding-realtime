# Visual decision models for continuous, low-latency understanding

Research and proposed specification · 9 December 2026 · Draft 2 — custom architecture as the primary research direction

**Literature follow-up:** [PRIOR_ART.md](PRIOR_ART.md) adds close precedents including VL-JEPA, AdaFocus/Uni-AdaFocus, QueryDet/AutoFocus and SkyAnchor. It supersedes any implied novelty of the broad combination below. The [custom architecture plan](CUSTOM_ARCHITECTURE.md) now focuses its candidate contribution on first-sighting tiny-object discovery under measured causal compute budgets, with preserved semantic transfer.

## Recommendation and evidence boundary

Design, build and train a **custom streaming visual judgment model** with parallel, typed outputs, inspired by Jev. The core research is a jointly trained combination of high-resolution visual discovery, budgeted region refinement, language-conditioned judgments and causal memory. Existing detectors and VLMs serve as experimental baselines, pretrained initialization and training teachers. The intended deliverable is our own trained model architecture. See [CUSTOM_ARCHITECTURE.md](CUSTOM_ARCHITECTURE.md) for the revised model and training programme. Benchmark a bare Raspberry Pi 5, a Pi 5 with an AI accelerator, and a Jetson-class reference separately.

**The complete requirement is not demonstrated by the public evidence reviewed.** Bare-Pi, general-purpose zero-shot understanding, reliable 10-metre golf-ball identification and under-200-ms reactions together are an ambitious research target. This is not a proof of impossibility. A Pi with acceleration and suitable optics is a credible experiment, but no latency or accuracy target below is a measured result. More compute will not fix an image in which the necessary visual detail was never captured.

The strongest immediate findings are:

1. **Jev is already multimodal.** Jev 1.13 accepts images; 1.14 adds boxes. TypeSafe labels image and Box features experimental. Its public bird-camera example reports 0.54 s median processing time per frame, with many frames requiring two requests. This is a hosted workflow result, not an edge benchmark. [J2–J5]
2. **Its transferable idea is the output contract:** evaluate many narrow questions against shared evidence, return typed values and probabilities, and let code implement the action policy. The exact proprietary network and RLCD objective are not disclosed in the sources reviewed. [J1, J6–J9]
3. **Pixel budget comes before model choice.** A 42.67-mm ball at 10 m occupies about 4.1 pixels at 1920-pixel width and 90° horizontal field of view, shrinking to 1.37 pixels if the full view is resized to 640 pixels. [H5; calculation below]
4. **Frame rate imposes a reaction floor.** At 3 fps, a new event can wait almost 333 ms before the next sampled frame. Under-200-ms onset-to-action cannot be a universal promise at that cadence, even with instantaneous inference.
5. **Open-vocabulary detection supplies the strongest fast-path precedents and baselines for our custom model.** YOLOE/YOLO-World and MobileCLIP2 supply useful initialization and teacher candidates; small VLMs provide richer semantic supervision with a larger and less predictable runtime cost. [M1–M12]

This report distinguishes **documented facts**, **architectural hypotheses**, **derived calculations**, and **proposed acceptance targets**. Primary documentation, papers and model cards were read directly. No Jev API calls, model inference, camera captures, or Raspberry Pi benchmarks were run. Search was used for discovery; the conclusions rely on the linked primary sources. This is a targeted architectural survey, not an exhaustive ranking of every model available in late 2026.

## 1. Functional and technical requirements

### Working interpretation

“Zero-shot” means adding a target class or query at deployment without collecting its task-specific training examples or updating model weights. Foundation pretraining is allowed. It does **not** mean the foundation model has never encountered golf balls. General distillation is allowed, but target-domain fine-tuning must be reported as a separate, relaxed track. Calibration using labeled target-domain examples is also adaptation: report an untouched zero-shot track and a separate calibrated track.

The system receives actual frames, or a reconstructable delta stream, at 3–10 fps. Every supplied frame must contribute to perception or track verification, within declared overload behavior. A periodically refreshed caption over a live video overlay is not equivalent to sampling every frame for new objects.

“No external triggers or crutches” is interpreted strictly for runtime evidence: **no GPS, IMU, microphone, club sensor, button, external object detector service, timestamp-based event script, human-selected crop, or manually announced event is needed to notice or react.** Camera pixels and state derived from earlier pixels are permitted. Fixed task configuration, model weights, scheduling clocks and deterministic policy code are necessary system machinery, not external event evidence. Evaluation timestamps and distance measurements belong to the evaluator and are hidden from the model.

A configured request such as “look for a golf ball” is a task definition, not an event trigger. Also test an unprompted general-object mode so a golf-only configuration cannot masquerade as general purpose. Internally generated crops and learned visual attention are permissible only if the system finds them itself; oracle crops are diagnostic tests only.

### Requirements register

| ID | Requirement | Status and proposed interpretation |
|---|---|---|
| F1 | General-purpose object identification | Open-vocabulary labels, multiple instances, boxes/points, confidence, explicit unknown/ambiguous/absent outputs. Semantic attributes are a separate capability from object category. |
| F2 | Visual-only autonomous reactions | No external runtime trigger; must start with an object already stationary in the first frame and with empty memory. |
| F3 | Continuous observation | Process every supplied frame at 3, 5 and 10 fps; report semantic processing coverage, frame drops and result age. Tracking counts as observation only when it uses the current frame. |
| F4 | Stationary golf ball at approximately 10 m | Mandatory anchor task. Identify and localize the actual ball among lookalikes; ordinary regulation-sized balls, not enlarged or marked substitutes. |
| F5 | Mall gift assistance | Identify products and visible attributes; ground suggestions in a configured recipient brief. Price/brand claims require readable visual text or visually supplied reference information. |
| F6 | Golf shot logging | Recognize visual event sequence, avoid counting practice swings, preserve uncertainty. Full airborne trajectory reconstruction is a separate requirement. |
| F7 | Conference face/name memory | Re-identify a previously associated face; learn a name from readable visual evidence such as a badge. Unseen faces without readable names remain unknown. |
| T1 | Processing latency | User preference: ideally <200 ms; user upper aspiration: subsecond. Measure exposure-to-action and received-frame-to-action separately. Proposed prototype gate: p95 exposure-to-action ≤200 ms, p99 <1 s. |
| T2 | Real-world reaction latency | Measure event-onset-to-action separately. Stretch target: p95 ≤200 ms at 10 fps. Do not imply this is met at 3 fps. Missed and late events count as failures. |
| T3 | Throughput | Sustained 10 fps with bounded queues; a serial 150-ms model is inadequate even though each isolated inference is below 200 ms. |
| T4 | Hardware | First tier: actively cooled Pi 5, 8 GB, stock clock. Second: Pi 5 + accelerator, explicitly a different BOM. Third: larger edge computer if needed. Pi Zero is not implied. |
| T5 | Offline operation | All required real-time inference local. Hosted Jev is a comparator or offline research tool, not an implementation satisfying the edge constraint. |
| T6 | Optical specification | Record sensor mode, real output resolution, horizontal FOV, focus, exposure, compression, and ball pixel diameter. No reliance on nominal camera megapixels alone. |
| T7 | Resource stability | Record peak memory, wall power, temperature, throttle state and 20-minute sustained performance. Initial memory envelope: ≤4 GB application RSS on the 8-GB Pi, a proposed target. |
| T8 | Output freshness and evidence | Each output carries source-frame timestamp/ID, observation vs prediction status, evidence location and last verification age. |
| Q1 | Ball accuracy | Proposed feasibility gate: ≥95% event recall within 1 s on the declared 10-m daylight slice; report ≤200-ms recall separately. Bound false alerts, not just frame accuracy. |
| Q2 | False reactions | Initial target ≤1 false ball alert/hour in representative negative footage; short pilot sets cannot certify this rate. |
| Q3 | Uncertainty | Report risk versus coverage, calibration and unknown-object errors. A system that abstains on everything fails recall. |
| Q4 | Reproducibility | Pin model/checkpoint, runtime, quantization, prompts, class vocabulary, camera configuration and thresholds before locked evaluation. |

The proposed evaluation gates cover accuracy, memory, power, environmental conditions and latency percentiles. Start with daylight, ordinary visibility and a largely unoccluded ball; measure low light, wet grass, partial occlusion and camera motion as explicit challenge slices rather than hiding them in a pooled score.

### Scope boundaries that affect feasibility

- **Naming a face is not zero-shot object classification.** A face does not encode a person's arbitrary name. Under the visual-only constraint, the association must previously have been seen, for example as a face and readable badge in the same encounter. Test face/name association errors as well as face recognition. Store only explicitly enrolled participant records for the prototype.
- **Choosing a gift requires a goal.** Visual evidence can establish that an item is a red scarf or has a readable price; it cannot establish a recipient's tastes without a configured brief. The brief need not trigger individual detections.
- **Shot detection is not ball-flight tracking.** At an illustrative 70 m/s, a ball travels 7 m between 10-fps frames and 23.3 m between 3-fps frames. A swing, ball disappearance and follow-through can support a shot hypothesis, but not prove impact when the critical interval is unseen. Precise flight, speed or landing location generally requires different capture geometry/cadence. A stronger processor cannot observe missing instants.
- **Class identity, instance identity and physical range differ.** “A golf ball” does not establish “my ball.” A monocular image alone does not supply reliable metric range for arbitrary objects. Ten metres is ground truth for the test, not a hidden input to the detector.

## 2. What Jev appears to be

### Publicly documented behavior

TypeSafe's September 2026 launch describes a new architecture, a parallel sampler and **Reinforcement Learning for Calibrated Decisions (RLCD)**. Its comparison describes evaluating outputs in parallel instead of generating a response token by token. The published 70–500-ms response range and large speedup factors are vendor workflow claims, not hardware-independent inference guarantees. The launch explicitly notes that its short-input demonstration favors the design, and that its Doom demonstration used structured text state, not camera pixels. [J1]

Current model documentation lists Jev 1.14.0 and 1.13.0; text and images are accepted. Native audio/video input is not supported, although a request can contain a short history of still frames. The state is ingested once, and each question is evaluated independently against it. A parallel-questions cookbook reports that batching 13 questions reduces repeated document processing and round trips. That evidence supports shared-context computation, but does not reveal the implementation. [J2, J3, J9]

| Primitive | Documented output | Consequence for our design |
|---|---|---|
| Noul | Probability that a yes/no proposition is true | Useful for `target_present`, `evidence_sufficient`, `event_occurred`; no separate Noul confidence is returned. |
| Choice | Distribution over supplied options and a selected option | Dynamic answer choices permit zero-shot task specification; add an explicit none/unknown route. |
| Score | Distribution over ordered levels, a score and confidence | Suitable for qualitative judgments; not a substitute for exact numerical measurement. |
| Box | One normalized bounding box and confidence | Jev always returns a box, even if the target is absent. Pair it with a presence question. It is not an unrestricted multi-object detection output. |

Jev's Choice confidence is **derived**, not independently predicted:

`confidence = (max_probability - 1/n) / (1 - 1/n)` for `n > 1` options.

For fixed n, thresholding both confidence and top probability adds no independent evidence. Score uses a different distribution-derived formula. The reviewed Box documentation does not justify assuming that its confidence shares the Choice formula or is a calibrated probability of a correct localization. Calibration across a distribution does not guarantee correctness on an individual image or a shifted environment. [J4, J6]

Images and Box require an experimental enablement header. The documented image limits are 280–1568 pixels on **each** side; oversized images are rejected rather than automatically resized to fit. This is an upload contract, not disclosure of the internal visual resolution. For a full 90° view at 1568 pixels wide, our golf ball occupies only about 3.35 pixels. Native-resolution crops would be essential to give Jev a fair tiny-object test. Its own Box guidance warns that targets a few dozen pixels wide in large images can be missed. [J3, J4]

The bird-camera cookbook is particularly informative: 101 sampled frames from 101 seconds of video, 1024×576 resolution, 178 requests, 77 frames needing a second request, and 0.54 s median summed request time per frame. It reports 101/101 bird-presence agreement and 132/133 correct species sightings on its hand-labeled clip. This is a small, vendor-produced, largely familiar-category demonstration; it is neither an independent generalization study nor proof of real-time tiny-ball detection. Four concurrent workers increase throughput without eliminating the latency of each frame's dependent requests. [J5]

### Likely architecture: hypotheses, not reverse-engineered facts

The most defensible abstraction is:

```text
shared text/image state representation
                + independent question/criterion representations
                → parallel question-conditioned evaluations
                → type-specific distributions or spatial values
                → deterministic typed serialization
```

Three implementations are consistent with the interface:

1. **Shared backbone plus query-conditioned heads.** A language or multimodal transformer encodes state; question/option tokens attend to it; classification, ordinal and spatial heads produce bounded outputs. Dynamic options are embedded descriptions, not necessarily fixed neurons for fixed classes. This is the cleanest implementation model to borrow.
2. **Modified language backbone with restricted parallel readout.** Reuse pretrained semantic representations and shared state caches, but replace long autoregressive generation with special query positions, candidate scoring or parallel readouts. The API does not establish whether attention is encoder-only, causal, bidirectional or hybrid.
3. **Shared representation plus specialized scoring modules.** A common state representation feeds several type-specific scorers or adapters, with software enforcing schema constraints. The returned JSON could obscure considerable internal computation.

Shared-state reuse and parallel answers are well supported. A particular transformer layout, parameter count, MoE design, vision encoder, patch size, reward function, or an assertion of “exactly one network forward pass” is **not** supported. “Parallel sampler” also does not prove Monte Carlo ensembles or independent draws. A public client SDK cannot disclose the server's network merely by exposing its output types.

RLCD is described as optimizing decisions and probabilities against outcomes. A plausible reproduction would train with proper scoring losses and calibration checks; that is an engineering proposal, **not the published RLCD algorithm**. There is no need to reproduce proprietary RL to begin testing the key hypothesis. Ordinary supervised/contrastive learning with a probabilistic output head can establish a useful baseline. [J7]

Type safety guarantees the output belongs to an allowed type/answer space. It does not guarantee that a returned ball box contains a ball. Likewise, selecting among three wrong class descriptions can produce a confident but false answer. TypeSafe's detailed documentation acknowledges model errors and experimental vision limitations; its broad “zero hallucinations” marketing should not be interpreted as zero factual errors. [J4, J8, J10]

### What transfers to vision

Transfer shared visual encoding, parallel atomic judgments, dynamic textual criteria, typed geometry, explicit uncertainty and code-controlled decisions. Do not transfer the hosted text speedup ratio to Pi vision. Removing output decoding leaves image encoding, high-resolution search, localization and memory traffic to be paid for. Nor does adding a classification head to a VLM automatically preserve zero-shot question understanding: the head must be trained to use question representations.

## 3. Multimodal and VLM alternatives

“VLM” covers both discriminative image–text encoders and generative visual assistants. For this application the first group is at least as important as the second.

| Family / candidates | Architectural relevance | Limitations and intended role |
|---|---|---|
| **CLIP / SigLIP / SigLIP 2** [M1, M2] | Image–text alignment enables classification against new text descriptions. SigLIP 2 improves localization/dense features and supports resolution/aspect-ratio variants. | Whole-image embedding is not a detector. Similarity or sigmoid output is not automatically a calibrated probability of target presence. Good semantic teacher/reference. |
| **MobileCLIP / MobileCLIP2-S0** [M3] | Efficient image–text encoders; cache text embeddings and perform cheap region–text scoring. MobileCLIP2-S0's card lists 11.4M image and 63.4M text parameters. | The advertised 1.5-ms image latency is on iPhone12 Pro Max, not Pi. Crop classification can fail under background/crop shifts. Strong candidate for region verification, not tiny-object discovery by itself. |
| **YOLO-World / YOLO-Worldv2** [M4] | Region–text contrastive learning and reparameterizable vision–language feature fusion; precompute vocabulary rather than run a language model for every frame. | Original headline 52 FPS is on V100. Compact backbones still lose small targets after downsampling. Prompt vocabulary and accelerator compilation require explicit handling. |
| **YOLOE** [M5] | RepRTA aligns text with regions; SAVPE supports visual prompts; LRPC uses a built-in vocabulary for prompt-free retrieval. A particularly relevant fast open-vocabulary architecture. | “Prompt-free” still has a finite vocabulary. Text-prompt capability is not arbitrary relational reasoning. Published speed comparisons use T4/iPhone, not Pi. Recommended fast-path baseline for the custom-model experiments. |
| **OWL-ViT / OWLv2** [M6] | Detection directly grounded in image–text models; scalable pseudo-box training. | Larger models are better accuracy references/teachers than assumed sub-200-ms Pi solutions. Useful to diagnose student/proposal failures. |
| **Grounding DINO** [M7] | Language-guided query selection and cross-modal feature/decoder fusion; handles referring descriptions. | More expensive fusion than a compiled detector; useful offline reference or larger-hardware comparator. Published zero-shot COCO performance is not evidence on tiny golf balls. |
| **Florence-2** [M8] | Unified prompted captioning, grounding, detection and segmentation with a sequence-to-sequence output interface. | Structured results still involve generated sequences. Valuable task-coverage comparator, not an assumed non-autoregressive decision model. |
| **SmolVLM-256M / SmolVLM2-500M** [M9] | Small vision encoder plus compact language model and aggressive visual-token reduction; video-capable variants. | Under-1-GB GPU inference memory for the 256M model does not imply sub-200-ms ARM latency. Token compression is a particular risk for distant targets. Smallest generative baseline. |
| **FastVLM-0.5B** [M10] | FastViTHD hybrid visual encoder reduces visual tokens and high-resolution encoding cost. | Reported 85× TTFT improvement is a specific comparison with LLaVA-OneVision, not a universal speedup. “0.5B” refers to the language-model size in the paper, not necessarily the whole system. Profile image encoding separately. |
| **Moondream 2; Moondream 3 preview** [M11] | Compact visual assistant with dedicated query/detect/point interfaces; useful comparison for task-oriented VLM outputs. | Latest preview is 9B total/2B active MoE, not a 2B-memory model. Its SigLIP-based multi-crop encoder and default reasoning mode introduce separate costs. Moondream 2 is the more relevant compact comparator. |
| **Qwen3-VL-2B** [M12] | Richer image/video understanding, multi-level visual integration and temporal support. | Candidate for larger edge hardware or semantic reference, not assumed every-frame Pi execution. Short answers still pay vision/prefill cost. |
| **VideoLLM-online** [M13] | Explicit streaming training and temporally aligned output; directly relevant to when to respond from visual evidence. | Paper's >10-fps result is on A100. Streaming behavior is useful inspiration, not an edge-performance demonstration. |
| **V-JEPA 2** [M14] | Predicts latent visual representations; potentially useful temporal backbone/teacher for event understanding without reconstructing pixels. | Distinct from Jev. Predictive representation is not automatically language-aligned detection, named identity, or calibrated action. Research option rather than starting deployment. |

Additional components: SAHI demonstrates that slicing can improve small-object detection without retraining, at extra inference cost. ByteTrack illustrates tracking-by-detection, but its MOT performance does not validate 3-fps egocentric golf. ArcFace-style embeddings are a better starting point for enrolled face identity than general CLIP similarity. These are building blocks, not complete solutions. [M15–M17]

## 4. Physical and timing feasibility

### Golf-ball pixel budget

Use the regulation minimum diameter D = 0.04267 m. For a small centered object at distance Z, a rectilinear camera of width W and horizontal field of view θ gives:

`diameter_pixels ≈ W × D / (2 × Z × tan(θ/2))`.

This is a pinhole approximation; off-axis distortion, lens quality, demosaicing, focus and motion affect usable information. [H5]

| Image width | Horizontal FOV | Ball diameter at 10 m |
|---:|---:|---:|
| 640 | 90° | 1.37 px |
| 640 | 60° | 2.37 px |
| 1568 | 90° | 3.35 px |
| 1920 | 90° | 4.10 px |
| 1920 | 60° | 7.10 px |
| 3840 | 90° | 8.19 px |
| 3840 | 60° | 14.19 px |
| 4608 | 60° | 17.03 px |
| 3840 | 30° | 30.58 px |

At 20 m these diameters halve. There is no universal pixel count at which recognition becomes reliable. Treat 12–20 pixels as an initial engineering aim for a reasonably exposed ball, **not an empirical guarantee**. At 4–8 pixels, a bright circular object may be detectable in good contrast but difficult to distinguish from white flowers, stones, litter or glints. Even 20 pixels does not guarantee visibility of distinguishing surface detail.

The Pi Camera Module 3 specifies 4608×2592, autofocus and **75° diagonal** FOV for the standard lens; do not substitute that number for horizontal FOV. Under a rectilinear 16:9 approximation, 75° diagonal corresponds to about 67.55° horizontal and a 14.7-pixel ball at full width. Its actual video crop/binning/output mode must be measured: a 12MP sensor does not guarantee a 12MP inference frame. HDR output is specified up to 3MP. [H4]

Recommendations:

- Preserve a high-resolution source buffer and derive the small global image separately. Crop from the source, never from an already downsized thumbnail.
- Try a single moderately narrow 4K/full-resolution camera first. Wider FOV increases situational coverage but reduces ball pixels. Fixed narrow optics sacrifice coverage; a dual wide/narrow camera is a possible visual-only BOM extension, not a free solution.
- A telephoto camera pointed by a wide-view detector inherits that detector's misses. A fixed narrow view only guarantees its own coverage; active search adds acquisition latency.
- Profile exposure/readout and autofocus. Head motion at an illustrative 30°/s, 4K width and 60° horizontal FOV yields roughly 17 pixels of center-image smear at 1/100 s exposure, versus about 1.7 at 1/1000 s. Outdoors, short exposure can matter as much as model size; indoors it costs signal-to-noise.
- Ordinary upsampling does not create missing evidence. Learned single-image super-resolution can invent plausible detail and must not be counted as independent confirmation. Multiframe reconstruction needs real subpixel observations and adds latency.

### Sampling delay and inference delay are separate

For persistent event onset uniformly distributed relative to frames:

`latency_onset ≈ wait_for_next_frame + exposure/readout + processing + output`.

At sampling frequency f, average waiting time is `1/(2f)` and p95 is `0.95/f`. If exposure-to-action costs a constant illustrative 90 ms:

| Rate | Mean sampling wait | p95 sampling wait | Illustrative p95 onset-to-action |
|---:|---:|---:|---:|
| 3 fps | 166.7 ms | 316.7 ms | 406.7 ms |
| 5 fps | 100.0 ms | 190.0 ms | 280.0 ms |
| 10 fps | 50.0 ms | 95.0 ms | 185.0 ms |

Real processing latency varies; percentiles do not generally add to produce the combined percentile. The table assumes constant processing specifically to expose the sampling limit. Measure the true distribution.

At 10 fps, worst-case sampling wait is nearly 100 ms, leaving about 100 ms for everything else if the desired bound is onset-to-action <200 ms. Mandatory two-frame confirmation adds another 100 ms and generally prevents that bound for new objects. Use a calibrated high-confidence single-frame path, with longer confirmation for ambiguous cases; count the latter as delayed/abstained in the ≤200-ms metric.

### Tiny-object search has a compute cost

At 4K, a 640×640 full-resolution tiling requires 24 tiles without overlap, or 32 tiles with a 512-pixel stride and edge-aligned final tiles. At an illustrative 10 ms per tile, serial tile processing alone costs 240–320 ms. Batching can improve throughput but costs memory and does not erase first-result latency. Exhaustive slicing is an important **accuracy reference**, not a free fast-path optimization. [M15]

A 3840×2160 RGB frame is 24.9 MB. At 10 fps, just one stream of such buffers is about 249 MB/s before extra copies, conversion or feature maps. Preserve YUV/luma paths where possible, avoid repeated copies and measure transfer/ISP costs. Delta streams must retain an initial keyframe and correct reconstruction; feeding pixel differences into a model trained on RGB is not equivalent to feeding a current image. Motion-only triggers miss initially stationary objects and cannot replace the required observation path.

## 5. Architecture options

| Option | Concrete implementation | Benefits | Main failure / feasibility position |
|---|---|---|---|
| A. Compact VLM on each frame | SmolVLM2-500M or FastVLM-0.5B, bounded output or trained parallel question heads | Simplest rich-language baseline; easy to ask new questions | Image/prefill cost remains; resize/token compression harms tiny objects. Bare-Pi <200 ms is unestablished. A new decision head requires training. |
| B. Open-vocabulary perception cascade | YOLOE/YOLO-World + high-resolution proposals/crops + MobileCLIP2 + visual tracks + typed policy | Most practical fast path, cached vocabulary, local and inspectable | Proposal recall limits the whole system. General predicates exceed contrastive class matching. Experimental baseline and training-data infrastructure. |
| C. Distilled visual decision network | Small shared visual pyramid, dynamic query encoder, parallel presence/box/attribute/event heads, bounded recurrent state | Closest edge analogue of Jev; less repeated computation; potentially strongest latency/utility tradeoff | Requires training data, careful distillation and held-out-query evaluation. Generality and calibration may be lost during compression. Primary research deliverable; B is a comparison baseline. |
| D. Larger-edge hybrid | Same B/C design on Jetson Orin Nano Super, plus small VLM for uncertain semantic queries | Easier runtime/compiler support; more room for tiles and richer semantics | Higher power/size; not a solution to optical ambiguity or low sampling rate. Preferred fallback if Pi fails measured gates. |

Build the custom architecture alongside a bounded optical and baseline study. Those experiments diagnose which components need innovation and establish an accuracy/latency reference; they do not make custom-model training conditional on off-the-shelf failure. A good oracle-crop classifier plus a poor full-frame detector points specifically toward high-resolution discovery as a research priority.

### Baseline B: perception cascade for comparison and teacher generation

```text
RGB camera / reconstructable deltas, 3–10 fps
                    |
          timestamped high-resolution frame buffer
                    |
       +------------+--------------------+
       |                                 |
low-resolution full-view           native-resolution branch
open-vocabulary detector           shallow dense proposals / tiles
       |                                 |
       +-------- region candidates ------+
                    |
       native-source crops + context padding
                    |
    cached text embeddings / region-conditioned classifier
                    |
       current-frame visual tracking + bounded memory
                    |
  parallel typed judgments, calibrated rejection, evidence age
                    |
        deterministic action policy and event log
                    |
      optional asynchronous compact VLM for hard semantics
```

1. **Always-on discovery.** Run the low-resolution global detector on every supplied frame. The tiny-object requirement additionally needs a high-resolution spatial path on every frame in the relevant field of view. A saliency or “white blob” heuristic alone is not sufficient: it may assist ranking but cannot be the sole discovery mechanism for a general-purpose model.
2. **Native-resolution discovery.** Begin with exhaustive tiling on stronger hardware to establish an accuracy reference. For edge deployment, investigate a shallow learned objectness pyramid preserving stride-2/4 spatial detail, followed by sparse region refinement. This is a proposed component, not an off-the-shelf promise. A separate tiny-object proposal branch must be tested on dark, colored and unfamiliar objects as well as golf balls.
3. **Bounded candidate scoring.** Experiment with 4, 8 and 16 highest-priority candidates per frame; prioritize uncertainty and new visual evidence, while reserving capacity for novel regions. Log overflow. A cap trades recall for compute in clutter; it does not justify silently omitting objects. At least one measurement must include all submitted candidates to expose this tradeoff.
4. **Semantic verification.** Compare crop-level MobileCLIP2-S0 against YOLOE's own region scores. Cache a broad default vocabulary and active task descriptions; include unknown/none handling and hard confounders. Prompt-free vocabulary retrieval gives general discovery, but its finite dictionary is declared. Updating targets must not require learned weight updates. If the compiler bakes a vocabulary into a graph, count rebuild/deployment cost and retain a route for runtime embedding scoring.
5. **Visual tracking.** Associate current-frame detections using geometry and appearance; camera-motion compensation must come from visual features. Track maintenance can be cheap, but label it as observed only after current-image verification. Never let predicted tracks independently trigger a new confirmed observation. Reacquisition must work without memory.
6. **Typed decisions.** Produce `present / absent / ambiguous / unknown`, boxes, label alternatives, task-specific probabilities and evidence quality. Thresholds and state transitions implement alerts, duplicate suppression and event logs. Derive all triggering evidence from pixels; timestamps control freshness and scheduling only.
7. **Slower semantic path.** OCR for visible price/badge text, richer gift-related judgments and ambiguous event reasoning may run asynchronously. Such answers have their own deadlines and evidence timestamps. They cannot retroactively make the fast path satisfy the latency requirement. If a query requires this path before acting, its full cost is included.

The prototype must honestly distinguish **every-frame observation** from **every-frame full open-ended reasoning**. It can deliver continuous boxes/tracks while updating semantic interpretation less frequently, provided novelty is actually detected on each supplied frame and stale labels are not asserted as new evidence. If every new arbitrary predicate must be resolved on every frame within 200 ms, that remains a stronger, unproven requirement.

### Primary architecture C: our custom edge visual judgment model

This is the architecture we intend to build and train. The dedicated [custom architecture specification](CUSTOM_ARCHITECTURE.md) expands the novel research hypotheses, training stages and ablations. A concrete starting envelope, to tune by measurement:

- A quantization-friendly convolutional/hybrid backbone and feature pyramid, approximately 5–20M parameters for the detector portion, with high spatial resolution preserved in an early branch.
- Region features plus a compact global context representation. Start with a separate MobileCLIP2 image encoder to preserve a known baseline; later distill region-aligned semantics into the shared backbone. Simply attaching a pretrained whole-image CLIP projection to arbitrary detector features is not a valid zero-shot solution.
- Text/query encoder run when the question set changes, then cached. Learn query-conditioned heads rather than a fixed “golf” neuron: presence, multi-instance geometry, class/attribute scores, visibility/quality and temporal predicates.
- A small causal recurrent state over bounded object slots and recent visual embeddings. Train for camera motion, occlusion, reappearance, scene cuts and startup with empty state. Optional latent-prediction distillation from video teachers can improve temporal features, but should earn its compute through ablation.
- Fixed maximum object slots with explicit overflow, unknown and no-object states. All heads are evaluated in parallel where possible; CPU code serializes valid output. Open-ended explanation is optional and outside the strict fast path.

Suggested training recipe, **not a claim about Jev internals**:

1. Initialize with broad image–text and region–text pretraining. Use open-vocabulary detectors and higher-capacity VLMs as teachers; annotate ambiguous cases with humans instead of trusting every pseudo-label.
2. Distill region embeddings and distributions, not only winning labels. Include multiple objects, empty scenes, confounders, contrast/scale degradation and previously unseen query wording.
3. Joint objective: region–text alignment + box/objectness losses + proper scoring losses for propositions/choices + temporal consistency/visibility supervision. Brier or log loss can support calibrated probabilities; no loss guarantees calibration after distribution shift.
4. Apply INT8 quantization-aware training where needed; measure tiny-object and calibration degradation. Keep sensitive projections/head accumulations at higher precision if the target runtime supports them.
5. Evaluate held-out categories, query compositions and environments. If golf-specific labels or golf-only distillation are introduced, report that model as adapted, not strict zero-shot.
6. Fit any post-hoc calibration on a disjoint development set; revalidate after quantization or runtime/compiler changes. Generic calibration and local environment calibration are separate tracks. [M18]

For a cascade, end-to-end recall cannot exceed proposal recall. Illustratively, 0.98 proposal recall × 0.97 conditional classification recall × 0.99 conditional policy retention = 0.941 final recall. This decomposition does not assume independence when the latter rates are conditional. A 95% end-to-end target therefore requires very high discovery recall; faster classification cannot recover an object never proposed.

### Hardware and latency budgets

| Tier | Known capability | Research decision |
|---|---|---|
| Pi 5 CPU baseline | Quad-core Cortex-A76 at 2.4 GHz, LPDDR4X, PCIe 2.0 ×1 and two camera/display transceivers. [H1] | Essential portability/efficiency baseline. Treat full requirement as high-risk. No assertion that a generative VLM meets 10 fps. |
| Pi 5 + AI HAT+ | Hailo-8L/8, 13/26 INT8 TOPS; camera-pipeline integration. [H2] | Attractive for compiled convolutional detection. Verify actual supported operators, graph partitioning and transfer cost; does not imply arbitrary generative VLM support. |
| Pi 5 + AI HAT+ 2 | Hailo-10H, 40 INT4 TOPS, 8 GB dedicated RAM, explicit local LLM/VLM support. Official product page says CV performance comparable to the 26-TOPS AI HAT+. [H3] | Include in the shortlist. Do not compare 40 INT4 TOPS directly with 26 INT8 TOPS or assume an arbitrary model compiles. |
| Jetson Orin Nano Super | 8 GB LPDDR5, 102 GB/s, advertised 67 INT8 TOPS, 7–25 W power modes. [H6] | Larger-edge reference/fallback; broader GPU runtime flexibility. Profile full pipeline at a specified power mode. |

Public model speedups and accelerator TOPS are not comparable end-to-end benchmarks. Exportability, unsupported operations, prompt updates, dequantization, memory bandwidth and contention can dominate. Benchmark both real camera ingestion and a replay loop; the latter alone omits camera costs.

An **allocated target budget**, not a prediction, for a 10-fps accelerated design is:

| Stage | Allocated time |
|---|---:|
| Exposure/readout/ISP handoff | 10 ms |
| Preprocessing and buffer handling | 8 ms |
| Global visual encoding/detection | 24 ms |
| Additional high-resolution proposal work | 12 ms |
| Crop refinement and semantic scoring | 24 ms |
| Tracking, calibration and policy | 5 ms |
| Output emission | 3 ms |
| Scheduling margin | 9 ms |
| **Total target** | **95 ms** |

The 12-ms high-resolution allowance is the most questionable line and must be tested first. If it fails, increase hardware, improve optical magnification, or relax timing/coverage explicitly. Do not obtain a passing score by assuming the crop is known. The sum is an engineering allocation, not a sum of measured p95 values. Independent stages may overlap; accelerator contention and pipeline queue age still count.

Allow at most a small bounded queue. On overload, a latest-frame policy can preserve responsiveness but violates all-frame processing; report dropped frames and failed event deadlines rather than presenting an artificially good latency score. Avoid sustained overload in the accepted configuration. Background semantic work must not stall the always-on path.

## 6. Lightweight evaluation designs

The goal is to falsify bad designs cheaply, then increase sample size only for candidates that pass. Use identical pixels and prompts across comparisons. Ground truth includes boxes/centres, category, visibility/ambiguity and event intervals. Preserve unmodified source recordings and reproducible sampling offsets. No training on the locked test set.

### E1 — Ball-at-10m feasibility set

**240 clips × 10 seconds:** 120 positive and 120 matched negative clips. Positive distribution: 60 at 10 m, 20 at 5 m, 20 at 15 m and 20 at 20 m. Pair negatives by scene, viewpoint and lighting without providing the pairing to the model. Use at least four distinct locations and multiple capture sessions; varied grass, bare ground, foliage, indoor practice surfaces, white flowers, pebbles, litter and reflections. Include white and colored balls, partial occlusion, handheld motion, edge-of-frame locations and multiple balls.

Reserve approximately one sixth for development/calibration and the rest for locked testing, grouping complete location/session pairs so near-duplicate frames cannot cross splits. Record distance and source pixel diameter for stratification, but hide distance metadata. Human annotators use closer reference views to establish true identity; those views are not model inputs.

For each scene, evaluate:

- Full-frame end-to-end discovery from empty state, including a stationary ball visible in frame one.
- An oracle native-resolution crop, **diagnostic only**, to separate classification failure from discovery failure.
- Low-resolution-only, exhaustive native-resolution tiling, and the proposed sparse path.
- Actual captures or controlled downsampling at different pixel diameters; synthetic resizing is supplementary and cannot replace optical tests.

Run 3/5/10-fps causal replay with several fixed sampling phases relative to event onset. Use a higher-rate source only to establish the onset and create replay variants; algorithms receive solely the scheduled frames. Confirm final timing with real camera operation at the target mode.

Primary metrics: event recall by 200 ms and by 1 s, first-detection delay, false alert episodes/hour, unknown/abstention rate, pixel-size-stratified recall, and localization. Report both IoU and centre error normalized by true ball diameter: tiny boxes make IoU sensitive to a few pixels. Predeclare a match rule, e.g. centre error ≤0.5 ball diameters, with IoU≥0.5 reported separately, one-to-one matching, and no credit for an oversized whole-frame box. Report box-size error as well. Late or missed events remain in the deadline denominator.

### E2 — Everyday open-vocabulary set

**400 images:** 320 positive/mixed scenes spanning 40 everyday categories, plus 80 target-absent or unknown-heavy scenes. Include products, clothing, tools, cups, toys, sporting objects and small household objects in clutter. Use multiple objects per scene, synonyms and attribute phrases; separate category recognition from “the small red item left of the mug.” Freeze a broad default vocabulary, then evaluate text-added targets without fine-tuning.

Hold out some query descriptions and compositions from development. Pretraining exposure is generally unknowable: call the result **zero-shot transfer on the evaluation data**, not proof that the model never saw a category. Include novel objects not represented by the candidate options to test rejection. An optional 200-image LVIS validation slice and a small ODinW slice can make comparisons reproducible, but don't substitute their scores for this application set. [D1, M7]

Metrics: per-class recall/precision, macro averages, tiny/medium/large slices, false positives on absent queries, localization, unknown rejection, and performance as vocabulary grows (10/100/1000 labels). Report query-update latency separately from cached-query steady state.

### E3 — Visual-only events and sampling stress

**60 clips:** 20 actual shots, 20 practice swings and 20 distractor/non-shot episodes. Include ball already present at startup, foot occlusion, ball picked up, camera panning away, abrupt cuts and ball disappearance without a shot. Add short novelty events lasting 50/100/200/500 ms and persistent appearances for general streaming tests.

Record the visible support for a shot hypothesis rather than assuming that disappearance equals contact. At low fps, some events are unobservable; label those cases and require uncertainty while also reporting overall recall. Do not exclude them silently. Evaluate sampling phase, time to alert, duplicate alerts, missed events, practice-swing false positives and behavior after blanked/frozen frames. GolfDB's swing-event annotations can supplement this set, but do not establish 10-m ball identification or airborne trajectory recovery. [D2]

### E4 — Conference identity/name memory

Use **20 consenting participants**, with a small visually observed enrollment encounter per participant (face plus readable badge) and later visits under different poses/lighting. Approximately 200 known-person query encounters and 200 unknown-person encounters create a lightweight pilot. Enrollment is memory formation, not zero-shot identity inference. In the stricter visual-only track, do not enter names by hand.

Include unreadable/partly occluded badges, two people beside one badge, repeated first names, lookalikes and face visibility too poor to identify. Test whether the system can abstain instead of attaching a guessed name. Measure correct-name recall, wrong-name rate, unknown-person false identification, erroneous badge-to-face association, reacquisition delay and forgetting/deletion behavior. Split by encounter/session, not adjacent frames. This pilot cannot substantiate production biometric error rates such as 10⁻⁴.

### E5 — Mall usefulness

**30 clips × about 20 seconds**, with 10 fixed recipient/task briefs. Include cluttered displays, unreadable prices, reflective packaging, visually similar products and repeated passes. Require an evidence box for each identification and a readable text crop for claims about price/brand. Score target discovery recall, unsupported attribute/price claims, useful-alert precision, duplicate alerts and alert latency. Distinguish fast object alerts from later semantic recommendations. An attractive generated recommendation that missed the requested item does not pass.

### E6 — Hardware and autonomy soak

For each finalist, run at least **20 minutes** per operating configuration, including clutter bursts and visually quiet scenes. Log frame timestamps, ingestion, perception starts/ends, each stage time, output time, drops, candidate counts/overflow, memory, temperature, throttling, power and model/runtime revisions. Report p50/p95/p99/max end-to-end latency, sustained fps and deadline-miss rate; also report time-to-first-result after startup and after query changes.

Disconnect network, supply no nonvisual event channels, randomize clip order, and scrub informative filenames and metadata. Test a stationary target on frame one with blank memory. Run controlled identical-pixel replays while perturbing irrelevant metadata; semantic outputs should not depend on it. Show that blank/frozen pixels cannot keep producing new confirmed detections from cached memory. Preserve timestamps solely for timing/freshness.

A delta-input variant must reconstruct the same current images as the full-frame stream; compare outputs and expose dropped-packet/keyframe recovery behavior. Do not assume an event camera is equivalent: a purely static scene can provide no new events, whereas a conventional frame still contains the ball.

### Baselines and ablations

Use this minimum comparison grid before building a new foundation model:

1. Whole-frame small VLM (short answer), plus crop-assisted variant.
2. YOLOE or YOLO-World at ordinary global resolution.
3. Same detector with exhaustive native-resolution slicing.
4. Same detector with sparse learned proposals and MobileCLIP2 verification.
5. Add/remove current-frame tracking and temporal memory.
6. Float versus INT8; native versus resized image; 3/5/10 fps; high-resolution branch on/off; 4/8/16 candidate cap.
7. Jev 1.14 presence + Box + confounder Choice on a small locked subset, **only as an optional hosted comparator**, with native crops prepared within upload limits. Log client wall time and network conditions. It does not qualify as a local deployment.
8. A simple white-blob/circle heuristic and, if available, a supervised golf-ball detector as diagnostic lower/upper practical baselines. Label the latter non-zero-shot. Neither replaces the general-purpose candidate.

Where compute permits, use OWLv2/Grounding DINO and a stronger VLM as accuracy references. Teacher outputs are not ground truth. In a cascade, report proposal recall, conditional classifier performance and policy rejection separately, as well as total system performance.

### Calibration, uncertainty and statistical limits

Measure Brier score/log loss on well-defined judgments, reliability diagrams with sample counts, and selective risk versus coverage. ECE is a supplementary metric and can conceal failures in small subgroups. Calibration must be checked separately by object pixel size, lighting and unknown/known status. Do not multiply correlated judgments or adjacent-frame probabilities as though they were independent evidence.

At 10 fps there are 36,000 frames/hour. A per-frame false-positive probability of 10⁻⁴ implies an expected 3.6 false-positive frames/hour, before event aggregation. Evaluate **false alert episodes/hour**, with a fixed deduplication rule, not a flattering raw-frame accuracy. A 0.5 Noul threshold or 0.95 similarity-derived “confidence” is not automatically an acceptable product threshold.

A short pilot screens bad systems; it cannot prove rare-error performance. With zero false alerts in 30 minutes, a simple Poisson one-sided 95% upper rate is about 6/hour. About three representative negative hours with zero alerts are needed even for an approximate upper bound of 1/hour, and clustering/nonstationarity can invalidate that simple model. Bootstrap by clip/session, not frame, for recall intervals and report counts alongside percentages. A 95% point estimate on a small 10-m subset is not proof of 95% population recall.

## 7. Experiment sequence and decision gates

1. **Optical gate.** Capture matched 10-m scenes with standard and narrower optics. Inspect native crops and pixel diameters; test an accuracy-reference model. If humans and strong reference models cannot reliably separate the ball from confounders, improve the camera/optics or narrow the environmental claim before optimizing inference.
2. **Discovery gate.** Compare oracle crops, full frames and exhaustive tiling. If crops work but global detection fails, focus on high-resolution discovery. If exhaustive tiling also fails, examine pretraining/category limits and domain shift; don't assume a custom decision head fixes it.
3. **Custom model and baseline milestone.** Implement the shared visual backbone, high-resolution discovery branch, query-conditioned parallel heads and causal state. Run frozen public-model baselines on E1/E2/E3 to establish comparisons while training the first custom model. Keep a separate adapted track if task-specific data becomes necessary.
4. **Deployment gate.** Compile and profile the exact candidate on bare Pi and Pi+accelerator, including camera, cropping, transfers and output. Reject apparent successes with growing queues, skipped novelty frames or stale results. If Pi compilation or the high-resolution stage misses budget, move to the Jetson reference without changing the test.
5. **Joint-training and novelty gate.** Train the custom model with region/text alignment, typed judgments, temporal evidence and measured compute-budget objectives. Test whether learned allocation and shared representations outperform the cascade and fixed-compute ablations at matched hardware, input resolution and latency. Require held-out-question and domain generalization as well as tiny-object accuracy.
6. **Product gate.** Evaluate face/name memory and mall utility after perception/latency are viable. These require additional semantics and state; passing ball detection does not prove those applications work.

If a relaxation is required, the recommended order is: **add acceleration / relax Pi-only compute**, then explicitly accept a lower reaction deadline at lower input rates, then narrow environmental/coverage claims. Change optics wherever needed because it is a separate prerequisite. Relax strict zero-shot by adding task-specific fine-tuning only as a named variant. Never relax visual-only triggering by quietly adding a club sensor, human crop or scripted cue.

The next concrete milestone is **a custom-model implementation specification and first trainable prototype, accompanied by optical feasibility captures and detector/crop baselines**. Training our own architecture is part of the plan. The early comparisons identify whether its main research effort belongs in visual discovery, semantic discrimination, temporal computation or deployment.

## Sources

All URLs below were accessed for this research on 9 December 2026. Vendor performance numbers are labeled as such in the report. References describe the scope of evidence rather than certifying every vendor claim.

### Jev / TypeSafe

- **J1** [Introducing System One Models & Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) — launch claims, parallel outputs, timing range, demo caveats.
- **J2** [Models](https://docs.typesafe.ai/models.md) — versions, modalities, shared state, context, no customer-specific fine-tuning.
- **J3** [Images](https://docs.typesafe.ai/images.md) — experimental status, placement, dimensions and API limits.
- **J4** [Box](https://docs.typesafe.ai/primitives/box.md) — single-box contract, no not-found answer, small-target guidance.
- **J5** [Feeder-cam visit log](https://docs.typesafe.ai/cookbooks/feeder_watch.md) — published visual workflow, accuracy counts and 0.54-s median.
- **J6** [Confidence](https://docs.typesafe.ai/confidence.md) — exact Choice/Score formulas, difference from probability.
- **J7** [AI primer](https://docs.typesafe.ai/introduction/machine-learning-primer.md) — RLCD's stated objective, without an implementation specification.
- **J8** [Don't Call It a Decision Model](https://typesafe.ai/blog/dont-call-it-a-decision-model) — judgments versus code-controlled decisions.
- **J9** [Parallel questions](https://docs.typesafe.ai/cookbooks/parallel_questions.md) — batched independent questions and shared input cost.
- **J10** [Model jaggedness](https://docs.typesafe.ai/model-jaggedness.md) — numeric, context, option-order and other failure modes.
- **J11** [Jev 1.14 release](https://typesafe.ai/blog/jev-1-14) — multimodality, Box and experimental rollout.

### Models and methods

- **M1** [CLIP](https://arxiv.org/abs/2103.00020); [SigLIP](https://arxiv.org/abs/2303.15343).
- **M2** [SigLIP 2](https://arxiv.org/abs/2502.14786).
- **M3** [MobileCLIP paper](https://arxiv.org/abs/2311.17049), [full text](https://arxiv.org/html/2311.17049v2); [MobileCLIP2 paper](https://arxiv.org/abs/2508.20691); [MobileCLIP2-S0 card](https://huggingface.co/apple/MobileCLIP2-S0).
- **M4** [YOLO-World](https://arxiv.org/abs/2401.17270).
- **M5** [YOLOE](https://arxiv.org/abs/2503.07465), [architecture full text](https://arxiv.org/html/2503.07465v1).
- **M6** [OWLv2 / Scaling Open-Vocabulary Object Detection](https://arxiv.org/abs/2306.09683).
- **M7** [Grounding DINO](https://arxiv.org/abs/2303.05499), including ODinW evaluation.
- **M8** [Florence-2](https://arxiv.org/abs/2311.06242).
- **M9** [SmolVLM paper](https://arxiv.org/abs/2504.05299), [256M model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), [SmolVLM2 release](https://huggingface.co/blog/smolvlm2).
- **M10** [FastVLM paper](https://arxiv.org/abs/2412.13303), [0.5B model card](https://huggingface.co/apple/FastVLM-0.5B).
- **M11** [Moondream 2 card](https://huggingface.co/vikhyatk/moondream2), [Moondream 3 preview card](https://huggingface.co/moondream/moondream3-preview).
- **M12** [Qwen3-VL-2B-Instruct card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).
- **M13** [VideoLLM-online](https://arxiv.org/abs/2406.11816).
- **M14** [V-JEPA 2](https://arxiv.org/abs/2506.09985).
- **M15** [SAHI](https://arxiv.org/abs/2202.06934).
- **M16** [ByteTrack](https://arxiv.org/abs/2110.06864).
- **M17** [ArcFace](https://arxiv.org/abs/1801.07698).
- **M18** [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599).

### Hardware, optics and data

- **H1** [Raspberry Pi 5 specifications](https://www.raspberrypi.com/products/raspberry-pi-5/).
- **H2** [Raspberry Pi AI HAT+](https://www.raspberrypi.com/products/ai-hat/).
- **H3** [Raspberry Pi AI HAT+ 2](https://www.raspberrypi.com/products/ai-hat-plus-2/), [AI HAT documentation](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html).
- **H4** [Camera Module 3 specifications](https://www.raspberrypi.com/products/camera-module-3/).
- **H5** [R&A Equipment Rules: Conformance of Balls](https://www.randa.org/en/roe/the-rules-of-equipment/part-4-conformance-of-balls), section 4.3 diameter.
- **H6** [Jetson Orin Nano Super](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/).
- **D1** [LVIS dataset](https://www.lvisdataset.org/).
- **D2** [GolfDB](https://arxiv.org/abs/1903.06528).
- **D3** [Perception Test](https://arxiv.org/abs/2305.13786) — additional source for future visual memory/temporal evaluation; use video-only inputs in this project.
