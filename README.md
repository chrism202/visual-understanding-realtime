# Real-time visual understanding on the edge

**How can a small device recognize what matters as it comes into view, even when the request changes?**

Imagine walking through a shop looking for a striped scarf, then asking whether the price is visible. The camera sees the same display for both questions. One answer depends on a pattern across the shelf. The other may depend on a few characters on a tag.

I’m exploring an open-vocabulary model that can reuse what it sees, inspect details on demand and decide when the image supports an answer. A new request changes the description the model looks for without requiring retraining. All event evidence comes from the camera.

**Project status** · System design, reproducible feasibility calculations and an evaluation protocol. Training and hardware benchmarks are pending.

## What makes this a streaming problem?

| Example | What the system needs to do |
| --- | --- |
| Find an item on a crowded shelf | Match a new description, distinguish similar objects and point to the right one. |
| Notice when someone picks up a set of keys | Distinguish a real change from a hand briefly blocking the view. |
| Recall a name at a conference | Link a face to a previously observed badge and withhold the name if the match is uncertain. |

The design targets a **Raspberry Pi 5** processing every supplied frame at **3–10 fps**, with a **200 ms** goal for object alerts at 10 fps. Sampling alone can take nearly 100 ms at that rate. A second frame can use up the rest of the budget.

That timing shapes the design. A clear sighting should be enough to flag an object immediately. A claim about what happened to it may require several observations. The [evaluation](RESEARCH.md) measures those tasks separately.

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

An exhaustive search of one 4K frame takes [32 overlapping crops](RESEARCH.md) at a crop width of 640 pixels and a stride of 512. I’d spend that compute selectively, reserving capacity on every frame for new objects. [Learned grouping](HNET_ASSESSMENT.md) lets the model compress repetitive regions, while a separate path keeps fine detail available for localization. The same visual features support multiple questions.

## How I’d test the design

I’d start with new descriptions and unfamiliar scenes, then vary the amount of detail, the camera motion and the time available to answer. A useful diagnostic is to give the classifier a correctly located crop. If it succeeds there but fails on the full frame, the search strategy deserves closer attention.

For object alerts, I’d measure **the fraction of appearances correctly identified and localized within 200 ms at a fixed false-alert rate**. For events and memory, I’d also measure missed changes, repeated alerts and incorrect associations. I’d keep simpler fixed pooling if learned grouping offered no advantage in accuracy, training cost or energy use.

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
