# Which visual details should survive compression?

[Overview](README.md) · [Model design](CUSTOM_ARCHITECTURE.md) · [Literature table](prior-art-matrix.csv)

A patterned jacket and a name badge compete for attention in a conference photo. The fabric contains hundreds of edges. A few small letters on the badge may carry most of the information needed to answer a question. Change the question to “Who is wearing stripes?” and the pattern becomes useful.

This is the central risk in applying learned compression to object discovery. The information that helps reconstruct an image can be very different from the information that answers a question about it. I’d judge a grouping method by what the model can still find after compression.

## What H-Net contributes

[Hwang, Wang and Gu](https://arxiv.org/abs/2507.07955) train a sequence model to decide which contextual representations pass into a more expensive inner network. A lightweight outer network operates at fine resolution. The inner network processes fewer units, then the decoder combines its output with fine features retained through a residual path. Nesting this structure lets the model learn several levels of abstraction.

The useful idea for vision is that the **size of the unit can depend on the content**. A large, uniform region might need one representation. A cluster of small neighbouring objects might warrant several. A fine feature can also contribute to more than one judgment, such as an object's identity, its boundary and its relationship to the ground.

Images introduce a geometric constraint. The last pixel in one scan line and the first in the next are consecutive in memory but usually far apart in the scene. The proposed router uses two-dimensional neighbourhoods and retains source coordinates so a coarse representation can still be traced to the pixels that support it.

## What the evidence supports

| Study | Reported result | Implication for this experiment |
| --- | --- | --- |
| [H-Net](https://arxiv.org/abs/2507.07955), §3.2, Fig. 6 and Table 5 | Hierarchical models reached comparable pre-decay perplexity with about 3.6× less data in a DNA sequence experiment. They had approximately twice as many parameters as the comparison models. | Track capacity, examples and compute separately. The multiplier is specific to that task. |
| [VLVLM](https://arxiv.org/abs/2612.06803), §5 | A learned image-token compressor matched fixed pooling’s performance retention with about 166,000 versus 665,000 fine-tuning examples. | Test a compressor after a pretrained encoder first. This experiment inherits the encoder’s knowledge and still pays its runtime cost. |
| [DC-DiT](https://arxiv.org/abs/2603.06351), §3–4 | Learned grouping on a two-dimensional latent grid reduced inference FLOPs by up to 36.8% in image generation. | Evaluate earlier routing, coordinate retention and detail recovery directly on detection tasks. |
| [Hiera](https://arxiv.org/abs/2306.00989) | A regular multiscale architecture with masked pretraining performs well on image and video recognition. | Use a strong fixed hierarchy to isolate the benefit of learning the grouping itself. |

Two details change the engineering decision. The original H-Net paper reports that its implementation could run up to roughly twice as slowly during training as a uniform model. VLVLM’s Appendix A reports a substantial accuracy loss in early attempts to place the router inside a pretrained vision encoder. Both results argue for measuring the cost of moving the router earlier, even when the predicted arithmetic savings look attractive.

## A controlled comparison

Keep source images, teacher outputs, initial weights, training objectives and evaluation prompts common across variants wherever their architectures permit. Compare at matched output budgets, then repeat at matched device latency. Record any differences in parameter counts and training cost.

| Variant | What changes | Question |
| --- | --- | --- |
| Fixed hierarchy | Regular spatial pooling | How far does a simple multiscale model get? |
| Late grouping | Learn groups after the visual encoder | Does grouping preserve useful semantics at a given token count? |
| Early grouping | Move one learned stage before the expensive visual layers | Do compute savings survive the routing overhead? |
| Two learned stages | Repeat the grouping inside the compressed representation | Does a second level improve transfer or discard small targets? |

For the early variants, repeat the comparison with and without the fine-detail path. Measure how often the correct location survives each stage, broken down by apparent object diameter. If average recognition improves while the smallest objects disappear, the aggregate score conceals a regression in the main use case.

Temporal reuse is a separate experiment. A model can exploit redundancy across frames after it has demonstrated first-frame discovery. An event visible now should be eligible for an immediate answer even if a longer temporal segment is still open.

## How to test the training-cost claim

Use nested 10%, 25%, 50% and 100% subsets of the development corpus, grouped by recording session. Keep held-out locations and descriptions fixed. Plot timely recall at the same false-alert rate against each of three quantities.

- **Unique data** counts distinct scenes and sessions. Adjacent frames can be nearly identical.
- **Training work** counts total examples processed, GPU-hours, teacher inference and any repeated runs.
- **Annotation effort** counts human labeling and review time, including corrections to teacher outputs.

A method that reaches the same quality with fewer scenes could lower collection costs even if it takes longer to train. A claim about the total cost needs both sides of that comparison. The [evaluation plan](eval-plan.csv) also tests whether any savings survive a change of camera, scene or requested category.
