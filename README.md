# Real-time visual understanding on the edge

A golf ball sits motionless in grass, ten metres from a camera. The first frame has no motion cue, no previous track and no hint about where to look. **How much of that frame can a model afford to discard?**

I chose this case to study a broader problem in open-vocabulary vision. A small device should be able to find something described in words, even when the object occupies only a few pixels. The design targets a Raspberry Pi 5, a continuous stream of 3–10 frames per second and a 200 ms reaction time at 10 fps.

**Project status** · System design, reproducible feasibility calculations and an evaluation protocol. Model training and device measurements are pending.

## Two constraints shaped the design

| Constraint | Calculation | Design consequence |
| --- | --- | --- |
| Detail | At a 90° horizontal field of view, the ball spans **4.1 pixels** across a 1920 px image. At 640 px it spans **1.4 pixels**. | Search for small objects while the original detail is still available. |
| Time | At 10 fps, an event can wait almost **100 ms** for the next frame. At 3 fps the wait can reach **333 ms**. | Let a clear first observation trigger a decision. Measure time from appearance as well as time from capture. |

The [camera and sampling estimates](RESEARCH.md) point to the same design choice. Give the first frame enough processing time and image detail to find a new object. Tracking can help on subsequent frames.

## Proposed architecture

```mermaid
flowchart TD
    A[Current frame] --> B[Shallow visual encoder]
    B --> C[Fine detail and candidate locations]
    B --> D[Learned grouping and scene context]
    C --> E[Inspect selected regions at source resolution]
    D --> E
    Q[Cached task description] --> E
    M[Prior visual memory] --> E
    E --> F[Presence, location and uncertainty]
    E --> G[Update memory for the next frame]
```

The design reserves part of each frame’s processing budget for new objects. I’m interested in [H-Net’s approach to learned grouping](HNET_ASSESSMENT.md) because a large patch of grass and a tiny object inside it may deserve very different amounts of computation. A separate path preserves fine detail for localization. The same scene representation supports multiple questions without generating a caption first.

## How I’d test the design

I’d give a classifier a correctly located crop, then ask the system to find the same object in the full frame. If both fail, the first question is whether the camera captured enough evidence. If only the full frame fails, the search strategy deserves attention.

The deciding metric is **the fraction of appearances correctly identified and localized within 200 ms at a fixed false-alert rate**. I’d keep simpler fixed pooling if learned grouping offered no advantage on that measure, training cost or energy use.

## Explore the design

- [Architecture and tradeoffs](CUSTOM_ARCHITECTURE.md) follows one observation from pixels to a decision.
- [Feasibility and evaluation](RESEARCH.md) derives the physical limits and specifies [six pilot evaluations](eval-plan.csv) and a [logging format](evaluation-contract.json).
- [Learned hierarchies](HNET_ASSESSMENT.md) examines how to distinguish data efficiency from lower training cost.
- [Related work](PRIOR_ART.md) connects design choices to the evidence in a [38-paper comparison](prior-art-matrix.csv).

## Reproduce the analysis

Run both scripts offline with Python 3.9+ and the standard library.

```sh
python3 feasibility.py
python3 build_prior_art_matrix.py
```

The first script regenerates the [optics](optics.csv), [sampling](sampling.csv) and [other estimates](derived-estimates.json). The second rebuilds the literature table from the included bibliographic records and review notes.
