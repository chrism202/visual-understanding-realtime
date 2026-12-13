# Related work · Generalization and latency in causal vision

[Abstract](README.md) · [Method](CUSTOM_ARCHITECTURE.md) · [Evidence table](prior-art-matrix.csv)

## 1. Open-vocabulary grounding

[MDETR](https://arxiv.org/abs/2104.12763) integrates text and image features to localize objects referred to by language. [OWLv2](https://arxiv.org/abs/2306.09683) and [Grounding DINO](https://arxiv.org/abs/2303.05499) extend the empirical basis for transfer beyond a fixed detection vocabulary. [YOLO-World](https://arxiv.org/abs/2401.17270) and [YOLOE](https://arxiv.org/abs/2503.07465) further address the execution cost of open-vocabulary recognition.

These methods motivate the use of a strong detector as a complete-system baseline. The specific question examined here concerns the interaction between semantic transfer and early visual selection. If a description refers to a category rarely selected during training, an accurate classifier may receive no representation of the relevant object. The proposed evaluation measures candidate retention and conditional recognition performance separately.

## 2. Direct visual judgments

[VL-JEPA](https://arxiv.org/abs/2512.10942) predicts a question-conditioned answer embedding and supports discriminative evaluation against candidate answers. This formulation permits semantic prediction without autoregressive text generation. [GUI-JEPA](https://arxiv.org/abs/2610.36877) scores candidate actions in parallel in a structured interface. Its accessibility tree provides candidates, whereas a visual discovery system must also infer their positions. The proposed comparison therefore includes localization cost and measures the marginal value of contextual prediction over [region–text similarity](https://arxiv.org/abs/2508.20691).

TypeSafe’s [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) provides a related interface for evaluating multiple questions against [shared evidence](https://docs.typesafe.ai/cookbooks/parallel_questions.md). Its public documentation describes the output semantics. The underlying architecture and detailed training objective remain undisclosed. Two documented properties inform the design. The [Box primitive](https://docs.typesafe.ai/primitives/box.md) can return a location for an absent target, motivating an independent presence judgment. [Choice confidence](https://docs.typesafe.ai/confidence.md) rescales the maximum choice probability for a fixed option count, motivating separate validation of prediction reliability.

## 3. Adaptive representations and region selection

Learned visual attention predates contemporary vision–language models. [Recurrent Models of Visual Attention](https://arxiv.org/abs/1406.6247) and [Learning to Zoom](https://arxiv.org/abs/1809.03355) establish task-dependent sampling. [AdaFocus V2](https://arxiv.org/abs/2112.14238) and [Uni-AdaFocus](https://arxiv.org/abs/2412.11228) combine global context with selective patch processing. Their video recognition setting allows information accumulated over a clip to determine the final answer. The timing of the first correct localization is a separate outcome.

[AutoFocus](https://arxiv.org/abs/1812.01600) identifies promising high-resolution regions. [QueryDet](https://arxiv.org/abs/2103.09136) reduces computation in high-resolution detection heads using spatial queries. [SAHI](https://arxiv.org/abs/2202.06934) provides an exhaustive slicing reference. These methods separate the cost of retaining spatial detail from the cost of semantic discrimination.

[H-Net](https://arxiv.org/abs/2507.07955) learns the units processed at successive levels of a sequence hierarchy. [VLVLM](https://arxiv.org/abs/2612.06803) learns variable-length groups after visual encoding, and [DC-DiT](https://arxiv.org/abs/2603.06351) learns spatial selection and expansion within a generative model. [LLaVA-Mini](https://arxiv.org/abs/2501.03895) illustrates the importance of transferring visual evidence into a question representation before compression. The [representation study](HNET_ASSESSMENT.md) tests a distinct supervision target derived from the difference in grounding error under local compression interventions.

## 4. Temporal reuse and new-object discovery

[Deep Feature Flow](https://arxiv.org/abs/1611.07715), [MotionDeltaCNN](https://arxiv.org/abs/2210.09887) and [Eventful Transformers](https://arxiv.org/abs/2308.13494) exploit temporal redundancy through feature propagation, sparse updates and caching. [Focus and Follow](https://arxiv.org/abs/2611.35694) uses historical attention to allocate patch density before visual encoding. [FoveaVLA](https://arxiv.org/abs/2610.20064) predicts where to obtain a subsequent high-resolution observation. These mechanisms make the distribution of recent observations relevant to the cost of processing the current one.

[MOTR](https://arxiv.org/abs/2105.03247) explicitly separates continuing tracks from new-object queries. [SkyAnchor](https://arxiv.org/abs/2607.19857) combines language-guided small-object segmentation, periodic semantic updates and recent tracking memory. The proposed model draws on both distinctions. The intervention of interest is the effect of reserving current-frame candidates at fixed total capacity when an unfamiliar object appears outside existing tracks.

## 5. Endpoint comparability

A streaming system can emit predictions frequently while introducing substantial delay before the first correct response to a new object. Published efficiency results depend on the event that starts the clock, the output that stops it and the evidence available at that point.

| Study | Reported quantity | Scope of inference |
| --- | --- | --- |
| [VL-JEPA, §4.6](https://arxiv.org/abs/2512.10942) | 2.85-fold reduction in decoding operations at comparable caption performance | Sequence clustering and segment midpoint selection can use subsequent observations. A causal response deadline requires a separate test. |
| [SkyAnchor, Table VII](https://arxiv.org/abs/2607.19857) | 5.8 outputs per second under asynchronous execution | The approximately 172 ms output interval leaves the delay to first recognition between semantic updates undetermined. |
| [Jev feeder-camera study](https://docs.typesafe.ai/cookbooks/feeder_watch.md) | 0.54 s median summed request time per frame | The hosted workflow used 178 requests for 101 frames. The figure includes its particular request structure. |

[BranchyNet](https://arxiv.org/abs/1709.01686) studies early termination of computation. [SelectiveNet](https://arxiv.org/abs/1901.09192) studies error conditional on accepting a prediction at a given coverage. The joint setting requires a third quantity, the fraction of all target appearances that receive a correct answer by the deadline. Reporting that fraction alongside false-alert rates prevents delayed or withheld predictions from disappearing from the analysis.

## 6. Scope of the proposed contribution

The literature establishes precedents for learned grouping, direct semantic prediction, adaptive refinement and separate discovery queries. The hypothesis examined here concerns the effect of **training region selection with paired, query-specific measurements of information loss** on the response-time distribution for held-out targets. The [ablation design](RESEARCH.md) separates this effect from additional training compute, stronger supervision, memory reuse and a higher candidate count.

The linked [evidence table](prior-art-matrix.csv) covers 38 selected papers and records the review depth for each. The additional links above identify detector baselines and vendor documentation. Reported results retain their original experimental scope. The survey is selective, and the proposed mechanism’s novelty and empirical advantage remain open to evaluation.
