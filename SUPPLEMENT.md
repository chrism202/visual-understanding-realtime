# Supplementary analysis · Sampling, imaging and deployment

[Abstract](README.md) · [Experimental protocol](RESEARCH.md) · [Analytical estimates](derived-estimates.json)

## A. Sampling and response latency

The elapsed time from physical onset to a correct response includes the wait for an informative frame, image acquisition, queueing, inference and emission. For a persistent target whose onset is uniform relative to a periodic camera schedule of frequency $f$, the sampling delay is uniform on $[0,1/f)$. Its mean is $1/(2f)$ and its 95th percentile is $0.95/f$.

| Input rate | Mean sampling wait | 95th percentile sampling wait | 95th percentile response under a constant 90 ms processing delay |
| ---: | ---: | ---: | ---: |
| 3 fps | 166.7 ms | 316.7 ms | 406.7 ms |
| 5 fps | 100.0 ms | 190.0 ms | 280.0 ms |
| 10 fps | 50.0 ms | 95.0 ms | 185.0 ms |

The last column adds an illustrative, fixed exposure-to-emission delay. Actual latencies require joint measurement because the percentiles of variable delays generally do not add. A persistent target with instantaneous processing can be observed within 200 ms on at most 60% of random arrival phases at 3 fps. At 10 fps, mandatory confirmation on a second frame consumes another 100 ms before processing. This distinction motivates separate reporting of onset, exposure and receipt times.

## B. Spatial resolution

For a small object of diameter $D$ near the optical axis of a rectilinear camera, projection into an image of width $W$ at range $Z$ and horizontal field of view $\theta$ yields the approximation

$$
d_{\mathrm{px}} \approx \frac{WD}{2Z\tan(\theta/2)}.
$$

A stationary golf ball provides a standardized size reference for the E1 imaging study. The [R&A equipment rules](https://www.randa.org/en/roe/the-rules-of-equipment/part-4-conformance-of-balls) specify a minimum diameter of 42.67 mm. The following estimates assume a range of 10 m.

| Image width | Horizontal field of view | Projected diameter |
| ---: | ---: | ---: |
| 640 px | 90° | 1.37 px |
| 1920 px | 90° | 4.10 px |
| 3840 px | 90° | 8.19 px |
| 3840 px | 60° | 14.19 px |
| 3840 px | 30° | 30.58 px |

The [standard Camera Module 3](https://www.raspberrypi.com/products/camera-module-3/) specifies a 75° diagonal field of view. For a rectilinear image with a 16∶9 aspect ratio, this corresponds to approximately 67.55° horizontally and a projected diameter of 14.7 pixels at full width. The actual video crop, exposure and focus determine usable detail. At 3840 px and 60° horizontal field of view, a camera rotating at 30° per second produces approximately 17.4 pixels of central smear during a 1/100 s exposure and 1.7 pixels at 1/1000 s.

E1 includes 120 positive ten-second clips and 120 matched negatives across at least four locations. The positive set contains 60 appearances at 10 m and 20 each at 5, 15 and 20 m. Vary clutter, occlusion, illumination and handheld motion. Split by session and reserve approximately one sixth for development. The proposed daylight criterion of 95% recall within one second at 10 m is specific to this optical reference. The primary generalization analysis uses E2.

## C. Candidate recall and rare errors

The probability of a correct alert can be decomposed into the probability of retaining the target, correct classification conditional on retention, and acceptance conditional on both. With illustrative rates of 0.98, 0.97 and 0.99, the product is approximately 0.941. This calculation requires no assumption of independent stages. It illustrates the potential cost of modest candidate loss before semantic evaluation.

Under a stationary Poisson model, zero false alerts over $T$ negative hours gives a one-sided 95% upper rate of $-\ln(0.05)/T$. A 30-minute observation gives an upper bound of approximately six episodes per hour. About three hours with zero episodes are necessary to reach one per hour. Temporal clustering, site heterogeneity and threshold selection on the same data invalidate a naive application of this bound. Independent sessions remain the units of replication.

## D. Secondary deployment protocol

The reference environment for the model comparison is held constant across variants. The deployment study then evaluates an actively cooled [Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/), accelerated configurations with [AI HAT+](https://www.raspberrypi.com/products/ai-hat/) or [AI HAT+ 2](https://www.raspberrypi.com/products/ai-hat-plus-2/), and a [Jetson Orin Nano Super](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/) reference where available. Report hardware, precision, compiler, operator fallback and power mode separately.

A 3840 × 2160 RGB frame occupies 24.9 MB. At 10 fps, one pass through the buffers moves approximately 249 MB/s. Covering the frame with 640 px square crops requires 24 tiles at nominal stride 640 or 32 at stride 512 with edge alignment. At a hypothetical 10 ms per serial crop, the search alone would take 240–320 ms.

Replay identical input streams and repeat with live capture. Include preprocessing, transfers, selection, refinement, state updates and emission. Record throughput, queue age, dropped observations, memory, power and throttling over at least 20 minutes per configuration. Report median, 95th and 99th percentile latency and deadline recall. Verify that a reconstructed delta stream produces the same observations as the corresponding full frames. Test restarts, scene cuts and frozen inputs separately.

## E. Reproducibility

Both scripts run offline with Python 3.9 or later and the standard library.

```sh
python3 feasibility.py
python3 build_prior_art_matrix.py
```

[feasibility.py](feasibility.py) produces the [projection table](optics.csv), [sampling table](sampling.csv) and [derived estimates](derived-estimates.json). [build_prior_art_matrix.py](build_prior_art_matrix.py) produces the [evidence table](prior-art-matrix.csv) from the included bibliographic records. These outputs describe analytical calculations and published evidence. Empirical model comparisons require the data collection and training specified in the [protocol](RESEARCH.md).
