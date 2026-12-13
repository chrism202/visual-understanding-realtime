# From visual descriptions to real-time decisions

[Overview](README.md) · [Feasibility and evaluation](RESEARCH.md) · [Related work](PRIOR_ART.md)

“Find the red mug beside the kettle” and “Has anyone picked it up?” share a scene but require different evidence. The first request combines appearance and spatial context. The second requires observations over time, including a way to distinguish a lifted mug from one briefly hidden by a hand.

My design separates **finding a candidate** from **deciding what it is**. The first operation needs broad coverage and high recall. The second benefits from detail, context and a description of the target. Separating them makes failures easier to measure, even when they share a trained encoder.

## What the model can use

At each step the model receives the current image, a set of task descriptions and bounded memory derived from earlier images. A description specifies what to look for. The system has to infer its location and the moment it becomes visible from pixels alone. It must also work with empty memory and with a general vocabulary when no specific target has been requested.

Zero-shot transfer means that a new description can be supplied without a weight update or examples from the deployment setting. Test categories may have occurred in broad pretraining. The [evaluation protocol](evaluation-contract.json) distinguishes zero-shot results from application-specific calibration or training.

## From a single frame to a sequence

### 1. Preserve the evidence

A shallow encoder extracts local features across the image. The camera buffer retains the original pixels until the model has selected regions for closer inspection. A compact representation supplies scene context, while a fine-resolution branch proposes locations that could contain objects.

A close view might show the rim and handle of a red mug. The wider view tells the model which of two nearly identical mugs sits beside the kettle. Linking local features to their image coordinates lets both observations inform the same answer.

### 2. Allocate a bounded amount of work

The model ranks candidate regions using the current image, the task description and prior observations. It reserves capacity for locations outside existing tracks. A tracked object can earn priority, but a new object must still have a route to the output on the same frame.

The proposed comparison varies the region limit across 4, 8 and 16 candidates and records how often the correct location falls below the cutoff. In clutter, a low limit can make runtime look excellent while systematically excluding the relevant object. An uncapped diagnostic run reveals the size of that tradeoff.

### 3. Answer questions with shared visual features

The model encodes a description when it changes and reuses the result across frames. A compact interaction layer combines that description with candidate features and scene context. Separate outputs represent presence, location, attributes and events. Swapping the positions of the two mugs while keeping their appearance fixed tests whether the model actually uses the spatial relation.

I’d treat presence and location as separate judgments. A model asked to choose among several boxes can pick the best one even when every box is wrong. Allowing an absent or ambiguous answer makes it possible to measure that failure directly.

### 4. Keep observation distinct from prediction

Memory stores an object's appearance separately from its last verified location and visibility. Each update records the source frame. If a hand covers the mug, the model can retain its last known position while marking it as unverified. Seeing the mug move with the hand provides stronger evidence of a pickup than disappearance alone. When the camera cuts to a different scene, the model must be able to rediscover the target from scratch.

Three decisions use this evidence differently.

| Decision | Example | Evaluation |
| --- | --- | --- |
| Inspect another region | A closer view could reveal a handle on a red container. | Additional correct answers per millisecond |
| Accept an answer | Current evidence supports a location, or remains ambiguous. | Error rate at a given fraction of answered queries |
| Issue an alert | A newly verified sighting may already have been announced. | Missed events and duplicate alerts |

## Why proposal recall matters

Consider a cascade in which the correct region survives search 98% of the time. The classifier identifies 97% of those regions, and the alert policy accepts 99% of those correct answers. The resulting recall is only **94.1%**.

```text
0.98 × 0.97 × 0.99 ≈ 0.941
```

These illustrative rates are conditional, so the calculation requires no independence assumption. With the last two rates held fixed, a 95% overall target requires about **98.9%** proposal recall, even before accounting for late results. This is why I’d measure the rank of the first correct candidate before tuning the classifier.

## Training strategy

The proposed model shares a visual encoder across discovery and recognition. Broad image–text pretraining supplies semantic knowledge. Training focuses on the new spatial grouping, region selection, question interaction and temporal updates.

| Stage | Training signal | Failure to watch for |
| --- | --- | --- |
| Spatial discovery | Region locations across scales, backgrounds, blur and occlusion | Tiny targets disappear during compression. |
| Semantic alignment | Region descriptions, attributes, absent queries and plausible distractors | The model chooses the nearest label even when none fits. |
| Visual memory | Causal clips with camera motion, cuts, re-entry and randomized resets | Old tracks become new detections without visual support. |
| Compute allocation | Improvement from extra region processing, missed first appearances and measured device costs | Average compute falls while difficult scenes miss the deadline. |

A larger teacher can provide offline region targets. Human review of ambiguous labels and an independent test set help detect inherited errors. Training can use annotated crops to estimate the value of additional computation. Live inference has to discover every crop itself.

## When the simpler design wins

I’d compare the coupled model with an open-vocabulary detector and crop classifier using the same camera inputs, text descriptions and false-alert target. Within the coupled model, the [hierarchy experiment](HNET_ASSESSMENT.md) isolates the value of learned grouping. Removing memory tests whether the gains survive a cold start.

The proposed architecture earns its extra complexity only if it improves timely recognition, energy use or training cost while preserving transfer to unfamiliar tasks. The final comparison includes image capture, candidate selection, data movement and output on the target device. A faster network can still produce an older answer if frames accumulate in a queue.
