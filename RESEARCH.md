# Feasibility and evaluation

[Overview](README.md) · [Architecture](CUSTOM_ARCHITECTURE.md) · [Related work](PRIOR_ART.md)

The system should recognize objects described in everyday language, follow them through a changing scene and report events when the images support them. It runs locally and observes each supplied frame at 3–10 fps. The central evaluation question is how well those abilities transfer when the scene, the request or the time available to answer changes.

## Evaluating generalization

I’d start by freezing the model and testing it on new descriptions, categories and locations. For each scene, vary one thing at a time. Changing “red mug” to “red mug beside the kettle” tests spatial reasoning. Moving the kettle tests whether the answer follows the scene. Removing the requested item tests whether the model can say it is absent.

The [six pilot designs](eval-plan.csv) separate recognition, event timing, memory, visual detail and device performance.

| Pilot | Proposed sample | What could go wrong |
| --- | --- | --- |
| E2 · Everyday objects | 400 images, 40 categories | The model recognizes familiar labels but fails on new descriptions or absent targets. |
| E5 · Shopping | 30 clips and 10 fixed briefs | The model finds the right item but attributes a nearby price to it. |
| E3 · Visual events | 60 clips with actions, near misses and distractors | A hand briefly covering an object looks like a pickup. |
| E4 · Conference memory | 20 enrolled volunteers and 400 encounters | The system binds a readable badge to the wrong person or guesses an unknown name. |
| E1 · Small objects | 240 matched positive and negative clips | Downsampling erases a small target before the classifier sees it. |
| E6 · Sustained operation | At least 20 minutes per hardware configuration | A short run hides growing queues, dropped observations or thermal throttling. |

For object recognition, report results separately for vocabularies of 10, 100 and 1,000 labels. For shopping, require visible evidence for price and brand claims. For event recognition, vary sampling phase at each input rate and mark cases where the available frames cannot resolve the action. Conference memory depends on a prior encounter in which a face and readable badge appear together. Score incorrect associations separately from failures to recall a name.

## Where the 200 ms goes

For a persistent object entering view at a random point between regular samples, the wait for the next frame is approximately uniform from zero to one frame interval. The mean wait is half the interval and the 95th percentile is 95% of it.

| Input rate | Mean sampling wait | 95th percentile wait | Illustrative 95th percentile reaction time |
| ---: | ---: | ---: | ---: |
| 3 fps | 167 ms | 317 ms | 407 ms |
| 5 fps | 100 ms | 190 ms | 280 ms |
| 10 fps | 50 ms | 95 ms | 185 ms |

The [sampling example](sampling.csv) assumes a constant 90 ms from exposure to alert. Real processing times vary, so the experiment measures the complete distribution directly. Adding separately measured percentiles would give an unreliable estimate.

At 10 fps a mandatory second frame costs another 100 ms. Strong evidence should be able to produce a first-frame alert. Ambiguous cases can wait for confirmation, with the delay reflected in the score. At 3 fps, even instantaneous inference cannot meet a 200 ms deadline for every arrival.

The test records three intervals to make the source of delay visible.

| Start | End | What the interval captures |
| --- | --- | --- |
| First physical visibility | Alert | User experience, including sampling delay |
| Exposure | Alert | Camera readout, buffering and computation |
| Frame received | Alert | Queueing, inference and output handling |

An object already visible at startup has no observable arrival time. That case uses the first exposure as its origin and is reported separately from targets entering a running stream.

## What full-resolution search costs

A 3840 × 2160 RGB frame occupies 24.9 MB. At 10 fps, one pass through those buffers moves about 249 MB/s before conversion, additional copies or feature maps. Covering the frame with 640 × 640 crops takes 24 tiles with a nominal 640 px stride or 32 with a 512 px stride. At an illustrative 10 ms per serial crop, the search alone would take 240–320 ms.

Exhaustive tiling is still a useful reference. It measures the value of retaining the source pixels. A selective search has to preserve enough of that accuracy to justify its lower cost.

## Locating the source of a missed detection

Run the same comparisons across categories and object sizes. Keep complete recording sessions together when splitting data. The model receives only the scheduled images and task descriptions. Filenames, measured distances and annotations stay with the evaluator.

| Comparison on the same scene | Interpretation if the first method succeeds and the second fails |
| --- | --- |
| Correctly located native crop vs. exhaustive search | Inspect candidate selection, crop boundaries and competition from distractors. |
| Exhaustive search vs. resized full frame | Determine which input scales lose the relevant visual detail. |
| Exhaustive search vs. learned selection | Inspect the true target’s rank and the number of regions discarded. |
| Single frame vs. memory enabled | Check whether existing tracks monopolize attention or stale evidence overrides new observations. |
| Untimed replay vs. live camera | Check buffering, image conversion, thermal throttling and queue growth. |

The known-location crop is a diagnostic control. Only autonomous search can earn a successful detection in the end-to-end evaluation.

### Scoring an appearance

The primary metric is the proportion of eligible appearances correctly identified **and** localized by the deadline. Count each appearance once. A missed, late or abstained answer remains in the denominator. Report the 200 ms and one-second results side by side at a common false-alert operating point.

The proposed targets for object alerts are a 95th percentile reaction time of 200 ms at 10 fps and at most one false alert per hour. The separate deadline-recall metric exposes failures that a latency percentile over successful responses alone could hide.

For small targets, moving a box a few pixels can change intersection over union substantially. Report centre error relative to target size alongside box-size error and intersection over union. Fix the one-to-one matching rule and the alert deduplication window before scoring.

## Worked example · A small stationary object at a distance

For a small object near the centre of a rectilinear camera image, the projected diameter in pixels is approximately

```text
image width × object diameter
─────────────────────────────────────────────
2 × distance × tan(horizontal field of view / 2)
```

A golf ball makes a convenient reference because its size is standardized. The [R&A equipment rules](https://www.randa.org/en/roe/the-rules-of-equipment/part-4-conformance-of-balls) specify a minimum ball diameter of 42.67 mm. At 10 m, the [projection estimates](optics.csv) give the following range.

| Image width | Horizontal field of view | Projected diameter |
| ---: | ---: | ---: |
| 640 px | 90° | 1.37 px |
| 1920 px | 90° | 4.10 px |
| 3840 px | 90° | 8.19 px |
| 3840 px | 60° | 14.19 px |
| 3840 px | 30° | 30.58 px |

A narrower lens buys more pixels at the cost of scene coverage. The [standard Pi Camera Module 3](https://www.raspberrypi.com/products/camera-module-3/) specifies a 75° **diagonal** field of view. With a rectilinear 16∶9 image, that corresponds to roughly 67.5° horizontally and a 14.7 px ball at the full 4608 px width. A real test needs the actual video mode, crop, focus and exposure.

Motion blur can dominate this calculation even when the ball is stationary. At 3840 px and 60° horizontal field of view, a camera rotating at 30° per second produces roughly 17 px of smear near the image centre during a 1/100 s exposure. At 1/1000 s the estimate falls to 1.7 px. In the longer exposure, the smear exceeds the projected diameter. A shorter exposure also collects less light, so the test pairs shutter settings with scene brightness.

The E1 pilot uses this reference object in 240 ten-second clips. Half contain a target, including 60 at 10 m and 20 each at 5, 15 and 20 m. Each positive has a matched negative with comparable lighting and viewpoint. The proposed captures span at least four locations, with varied backgrounds, coloured balls, flowers, pebbles, reflections, partial occlusion and handheld motion.

Reserve roughly one sixth of the recordings for development and keep the remainder locked. A closer reference view can support human annotation. For the daylight 10 m subset, the proposed goal is 95% recall within one second. This measures the limits of the camera and search method on one target. E2 separately measures transfer across object categories.

## Estimating rare errors

The 120 negative clips in E1 total only 20 minutes. Even observing zero false alerts over **30 minutes** would give a one-sided 95% Poisson upper bound of roughly six alerts per hour. With zero alerts over duration `T` in hours, that bound is `−ln(0.05) / T`. A one-per-hour upper bound takes about three representative hours under the model assumptions. Correlated scenes and changing conditions warrant longer, varied sessions.

Report counts alongside rates and estimate uncertainty by session or clip. Adjacent frames share visual evidence. For probabilistic outputs, also inspect calibration by target size and lighting and plot error against the fraction of queries answered.

## Device comparison

Start with an actively cooled [Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/) and report accelerated Pi configurations separately. The [AI HAT+](https://www.raspberrypi.com/products/ai-hat/) and [AI HAT+ 2](https://www.raspberrypi.com/products/ai-hat-plus-2/) support different workloads and numerical formats. A [Jetson Orin Nano Super](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/) provides a larger hardware reference if the Pi cannot sustain the workload.

Replay the same images on each device and repeat with live capture. Include preprocessing, host transfers, unsupported operations that fall back to the CPU, scoring and alert emission. Sustaining 10 fps requires processing ten new frames each second without a growing backlog. Report dropped frames, overflow, power, memory, temperature and latency percentiles together.

The [logging contract](evaluation-contract.json) distinguishes observed frames, predictions, drops and unreadable inputs. Blank images, frozen streams, scene cuts and restarts test whether cached state can generate an unsupported new alert. For delta inputs, compare reconstructed frames against the full-image stream.

All analytical values are reproducible with [feasibility.py](feasibility.py). The [architecture](CUSTOM_ARCHITECTURE.md) describes which model choices these experiments are designed to distinguish.
