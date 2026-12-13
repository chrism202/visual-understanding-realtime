# Design choices in context

[Overview](README.md) · [Model design](CUSTOM_ARCHITECTURE.md) · [38-paper comparison](prior-art-matrix.csv)

Several research systems can spend more computation on selected regions or carry object information across frames. The open question for this design is what happens **the moment a small object appears outside the region the model was watching**. That question changes how I interpret results on video throughput, compression and tracking.

## What should a visual decision model return?

[TypeSafe’s Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) offers a useful interface for asking multiple questions about shared evidence. Its [model documentation](https://docs.typesafe.ai/models.md) and [parallel question example](https://docs.typesafe.ai/cookbooks/parallel_questions.md) describe the behaviour available to an application. Several network designs could produce it. A shared encoder with question-conditioned output heads is the design I’d test here. Jev’s underlying network and training objective remain proprietary.

Two details in that interface have consequences for a camera application.

- The [Box primitive](https://docs.typesafe.ai/primitives/box.md) returns a location even when the target is absent. A separate presence judgment lets the application reject a plausible location.
- [Choice confidence](https://docs.typesafe.ai/confidence.md) rescales the highest option probability relative to a uniform choice. For a fixed option count, thresholding both values supplies the same evidence twice. The proposed model evaluates answer reliability on held-out observations.

[VL-JEPA](https://arxiv.org/abs/2512.10942) offers a concrete way to answer visual questions without generating a sentence. It predicts a semantic representation conditioned on the image and question. Candidate answers can be compared in that space. [MDETR](https://arxiv.org/abs/2104.12763) demonstrates how text can also condition localization. Together they motivate a shared visual representation with separate semantic and spatial outputs.

A useful control is simple region–text similarity using [MobileCLIP2](https://arxiv.org/abs/2508.20691). If it handles category requests as well as a richer interaction layer, the additional computation may be justified only for relations or attributes.

## Where should the system spend its time?

| Approach | What it buys | What could fail on the first frame |
| --- | --- | --- |
| Full-frame detection with [YOLO-World](https://arxiv.org/abs/2401.17270) or [YOLOE](https://arxiv.org/abs/2503.07465) | Efficient scoring against a configured vocabulary | Uniform resizing can erase the object. |
| Exhaustive slicing with [SAHI](https://arxiv.org/abs/2202.06934) | Coverage at a chosen local scale | A correct answer may arrive after the deadline. |
| Selective refinement with [AutoFocus](https://arxiv.org/abs/1812.01600) or [QueryDet](https://arxiv.org/abs/2103.09136) | More computation near likely small objects | A missed proposal prevents later classification. QueryDet also pays for the underlying feature pyramid. |
| Learned patch selection with [AdaFocus V2](https://arxiv.org/abs/2112.14238) and [Uni-AdaFocus](https://arxiv.org/abs/2412.11228) | Joint training of a cheap global view and expensive local processing | A scene may be easy to classify while a new object remains hidden. |

These alternatives motivate the [comparison protocol](RESEARCH.md). Run each on identical images and record both candidate recall and the time of the first correct answer. The distinction reveals whether a gain comes from seeing more objects or classifying the same proposals more accurately.

The [H-Net assessment](HNET_ASSESSMENT.md) considers a complementary choice. A crop selector decides where to look again. A learned hierarchy decides which details should stay distinct as the model builds its first representation. Both decisions can lose evidence, so they need separate controls.

## What can memory safely reuse?

[SkyAnchor](https://arxiv.org/abs/2607.19857) is a close system comparison. It combines language-guided small-object segmentation with persistent semantic anchors and recent tracking state. The design separates an object’s identity from its current position. [MOTR](https://arxiv.org/abs/2105.03247) makes a second useful distinction between continuing tracks and queries for new objects. Together these suggest reserving capacity for discovery even when memory is full.

Visual feedback can guide the next allocation. [Focus and Follow](https://arxiv.org/abs/2611.35694) reuses previous attention, while [FoveaVLA](https://arxiv.org/abs/2610.20064) predicts where to inspect a higher-resolution crop. For a handheld camera, a sudden pan can make the previous location irrelevant in one frame. The comparison therefore includes cuts, new targets outside the previous focus and startup with no history.

[MotionDeltaCNN](https://arxiv.org/abs/2210.09887) and [Eventful Transformers](https://arxiv.org/abs/2308.13494) show how to reuse computation across similar frames. MotionDeltaCNN’s moving-camera evaluation includes a subset where visual alignment works reliably. Blur, parallax and large movements between 3 fps samples are important stress cases for that assumption.

## Which timing claims transfer?

| Reported result | What it measures | What remains to measure here |
| --- | --- | --- |
| [Jev feeder-camera example](https://docs.typesafe.ai/cookbooks/feeder_watch.md) · 0.54 s median per frame | Summed hosted request time across a particular workflow, with 178 requests for 101 frames | Local camera-to-alert latency and generalization to unfamiliar scenes |
| [SkyAnchor, Table VII](https://arxiv.org/abs/2607.19857) · 5.8 fps on Jetson AGX Orin | About 172 ms between outputs with asynchronous scheduling and periodic semantic updates | Time to recognize a target arriving between updates, including queueing and the first semantic evaluation |
| [VL-JEPA, §4.6](https://arxiv.org/abs/2512.10942) · 2.85× fewer decodes | Caption quality under adaptive decoding. The evaluation clusters an embedding sequence and selects segment midpoints. | A causal decision using only evidence available at the deadline |

The same issue arises with candidate selection. [GUI-JEPA](https://arxiv.org/abs/2610.36877) scores candidate actions in parallel, but an accessibility tree supplies the candidates. A camera has to generate its own candidates from pixels. The time for that search belongs in the measurement.

## When should the model abstain?

[BranchyNet](https://arxiv.org/abs/1709.01686) explores when a model can exit early. [SelectiveNet](https://arxiv.org/abs/1901.09192) explores when to reject a prediction under a coverage constraint. A difficult frame can justify more computation, an uncertain answer or both. The [evaluation design](eval-plan.csv) records deadline misses, coverage and false alerts together so that answering fewer questions cannot by itself make a model look more reliable.

The [literature table](prior-art-matrix.csv) records source links, review depth and limitations for each paper. The numbers above come from the linked authors and vendors. Results from recent preprints are useful for designing comparisons and await independent replication.
