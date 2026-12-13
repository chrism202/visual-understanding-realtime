# Real-time visual understanding

Can a Raspberry Pi recognize a stationary golf ball 10 metres away on the first frame it appears, while also recognizing everyday objects described in natural language?

This repository contains a **research proposal and evaluation plan** for building and training a visual model that can do both. The model would inspect every incoming frame at 3–10 fps, using only camera images and memory derived from earlier frames. The preferred reaction time is under 200 ms. The model, training pipeline and device benchmarks are still future work.

## Proposed architecture

The first experiment compares a fixed visual hierarchy with one or two learned grouping stages inspired by H-Net. The model can compress repetitive background regions while keeping a separate path for fine detail. Both paths contribute to decisions about object presence, location and events.

```mermaid
flowchart LR
    F[Current frame] --> E[Local visual features]
    E --> D[Fine detail and location]
    E --> H[Learned spatial grouping]
    H --> S[Semantic features]
    Q[Task descriptions] --> S
    M[Memory from prior frames] --> S
    S --> J[Object and event decisions]
    D --> J
    S --> U[Update memory for next frame]
```

The central test is whether the model can find a small object **before it has a track to follow**. At a 90° horizontal field of view, a golf ball at 10 m spans about 4.1 pixels in a 1920-pixel-wide frame. Resizing the whole view to 640 pixels leaves about 1.4 pixels. Timing also depends on the camera. At 3 fps an event can wait 333 ms for the next frame, so the evaluation measures sampling delay separately from processing time.

## Research guide

| Document | What it covers |
| --- | --- |
| [Model architecture and training](CUSTOM_ARCHITECTURE.md) | Proposed modules, optimization objectives, zero-shot transfer and comparisons |
| [H-Net assessment](HNET_ASSESSMENT.md) | Evidence for learned grouping and how to test whether it reduces training data and GPU-hours |
| [Requirements and feasibility](RESEARCH.md) | TypeSafe AI’s Jev, vision-language models, camera geometry, hardware options and acceptance criteria |
| [Prior art](PRIOR_ART.md) · [38-paper comparison](prior-art-matrix.csv) | Closest precedents, original sources and the limits of reported results |
| [Evaluation plan](eval-plan.csv) · [Logging contract](evaluation-contract.json) | Six proposed evaluations covering golf, general recognition, events, conference memory, shopping and sustained device operation |

## Reproduce the estimates and literature table

Run these commands from the repository root with Python 3.9 or later. Both scripts use the standard library and run offline.

```sh
python3 feasibility.py
python3 build_prior_art_matrix.py
```

[feasibility.py](feasibility.py) regenerates the [optics table](optics.csv), [sampling table](sampling.csv) and [derived estimates](derived-estimates.json). The sampling example assumes a constant 90 ms from exposure to action. All values are analytical estimates.

[build_prior_art_matrix.py](build_prior_art_matrix.py) rebuilds the paper comparison from curated notes and bibliographic details included in the script. Each row links to the original paper and records how much of it was reviewed.
