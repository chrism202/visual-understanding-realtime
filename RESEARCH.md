# Feasibility and evaluation

[Overview](README.md) · [Architecture](CUSTOM_ARCHITECTURE.md) · [Related work](PRIOR_ART.md)

The design target is a visual system that identifies and localizes a stationary golf ball at ten metres while retaining the ability to recognize everyday objects described in words. It runs locally, observes each supplied frame at 3–10 fps and uses prior visual observations as its only event history.

I chose a stationary target because it puts the burden of discovery on the current image. A motion trigger has no signal when the camera starts with the ball already in view. The calculations below establish what the camera and sampling schedule permit. The proposed experiments then separate optical, recognition and deployment failures.

## How much evidence reaches the model?

For a small object near the centre of a rectilinear camera image, the projected diameter in pixels is approximately

```text
image width × object diameter
─────────────────────────────────────────────
2 × distance × tan(horizontal field of view / 2)
```

The [R&A equipment rules](https://www.randa.org/en/roe/the-rules-of-equipment/part-4-conformance-of-balls) specify a minimum ball diameter of 42.67 mm. At 10 m, the [projection estimates](optics.csv) give the following range.

| Image width | Horizontal field of view | Projected diameter |
| ---: | ---: | ---: |
| 640 px | 90° | 1.37 px |
| 1920 px | 90° | 4.10 px |
| 3840 px | 90° | 8.19 px |
| 3840 px | 60° | 14.19 px |
| 3840 px | 30° | 30.58 px |

A narrower lens buys more pixels at the cost of scene coverage. The [standard Pi Camera Module 3](https://www.raspberrypi.com/products/camera-module-3/) specifies a 75° **diagonal** field of view. With a rectilinear 16∶9 image, that corresponds to roughly 67.5° horizontally and a 14.7 px ball at the full 4608 px width. A real test needs the actual video mode, crop, focus and exposure.

Motion blur can dominate this calculation even when the ball is stationary. At 3840 px and 60° horizontal field of view, a camera rotating at 30° per second produces roughly 17 px of smear near the image centre during a 1/100 s exposure. At 1/1000 s the estimate falls to 1.7 px. In the longer exposure, the smear exceeds the projected diameter. A shorter exposure also collects less light, so the test pairs shutter settings with scene brightness.

A useful first experiment is to show a human reviewer and a strong reference classifier a native-resolution crop containing either a ball or a matched distractor. If neither can distinguish them reliably, changing the capture conditions has higher priority than optimizing the model.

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

A ball already visible at startup has no observable arrival time. That case uses the first exposure as its origin and is reported separately from targets entering a running stream.

## What full-resolution search costs

A 3840 × 2160 RGB frame occupies 24.9 MB. At 10 fps, one pass through those buffers moves about 249 MB/s before conversion, additional copies or feature maps. Covering the frame with 640 × 640 crops takes 24 tiles with a nominal 640 px stride or 32 with a 512 px stride. At an illustrative 10 ms per serial crop, the search alone would take 240–320 ms.

Exhaustive tiling is still a useful reference. It measures the value of retaining the source pixels. A selective search has to preserve enough of that accuracy to justify its lower cost.

## The first experiment

The [ball pilot](eval-plan.csv) specifies 240 ten-second clips. Half contain a target, including 60 at 10 m and 20 each at 5, 15 and 20 m. Each positive has a matched negative with comparable lighting and viewpoint. The proposed captures span at least four locations, with varied backgrounds, coloured balls, flowers, pebbles, reflections, partial occlusion and handheld motion.

Group entire locations and recording sessions across splits. Reserve roughly one sixth for development and keep the remainder locked. A closer reference view can support human annotation. The model receives only the scheduled frames, with filenames, measured distances and annotations withheld.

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

For a tiny target, moving a box a few pixels can change intersection over union substantially. Report centre error in ball diameters, box-size error and intersection over union. A candidate matching rule uses one-to-one assignment and a centre within half a diameter, with a predeclared size tolerance to exclude oversized boxes. Freeze the rule and the alert deduplication window before scoring.

The initial engineering goals are 95% recall within one second for daylight 10 m scenes, at most one false alert per hour and a 95th percentile reaction time of 200 ms at 10 fps. The separate deadline-recall metric exposes failures that a latency percentile over successful responses alone could hide.

### How much confidence can the pilot support?

The 120 negative clips total only 20 minutes. Even observing zero false alerts over **30 minutes** would give a one-sided 95% Poisson upper bound of roughly six alerts per hour. With zero alerts over duration `T` in hours, that bound is `−ln(0.05) / T`. A one-per-hour upper bound takes about three representative hours under the model assumptions. Correlated scenes and changing conditions warrant longer, varied sessions.

Report counts alongside rates and estimate uncertainty by session or clip. Adjacent frames share visual evidence. For probabilistic outputs, also inspect calibration by target size and lighting and plot error against the fraction of queries answered.

## Testing transfer beyond the golf scene

The [six evaluation designs](eval-plan.csv) use separate tasks to test capabilities that the ball experiment cannot establish.

| Pilot | Sample | What could go wrong |
| --- | --- | --- |
| E2 · Everyday objects | 400 images, 40 categories | A model matches familiar labels but fails on new descriptions, attributes or absent targets. |
| E3 · Visual events | 20 shots, 20 practice swings, 20 distractors | A disappearance gets counted as a shot, or contact falls between frames. |
| E4 · Conference memory | 20 enrolled volunteers and 400 encounters | The system associates a readable badge with the wrong person or guesses an unknown name. |
| E5 · Shopping | 30 clips and 10 fixed briefs | A useful match gets missed or an unreadable price gets asserted. |
| E6 · Sustained operation | At least 20 minutes per hardware configuration | A short benchmark hides growing queues, dropped observations or thermal throttling. |

For E2, freeze the model and prompts before testing held-out descriptions, categories and locations. Report vocabulary sizes of 10, 100 and 1,000 separately. For E3, vary the sampling phase at each input rate and label events with insufficient visual evidence. For E4, the association comes from seeing a face and a readable badge together during enrollment. For E5, require a visible source for price or brand claims.

## Device comparison

Start with an actively cooled [Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/) and report accelerated Pi configurations separately. The [AI HAT+](https://www.raspberrypi.com/products/ai-hat/) and [AI HAT+ 2](https://www.raspberrypi.com/products/ai-hat-plus-2/) support different workloads and numerical formats. A [Jetson Orin Nano Super](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/) provides a larger hardware reference if the Pi cannot sustain the workload.

Replay the same images on each device and repeat with live capture. Include preprocessing, host transfers, unsupported operations that fall back to the CPU, scoring and alert emission. Sustaining 10 fps requires processing ten new frames each second without a growing backlog. Report dropped frames, overflow, power, memory, temperature and latency percentiles together.

The [logging contract](evaluation-contract.json) distinguishes observed frames, predictions, drops and unreadable inputs. Blank images, frozen streams, scene cuts and restarts test whether cached state can generate an unsupported new alert. For delta inputs, compare reconstructed frames against the full-image stream.

All analytical values are reproducible with [feasibility.py](feasibility.py). The [architecture](CUSTOM_ARCHITECTURE.md) describes which model choices these experiments are designed to distinguish.
