# Method · Query-conditioned visual compression for causal recognition

[Abstract](README.md) · [Related work](PRIOR_ART.md) · [Representation study](HNET_ASSESSMENT.md) · [Experimental protocol](RESEARCH.md)

## 1. Problem formulation

Let $X_t$ denote the image acquired at time $s_t$, $q$ a textual description available before the target appears, and $M_{t-1}$ a bounded state derived from earlier images. The model produces a set of candidate boxes, relevance scores, a presence judgment and an updated state.

$$
(\widehat{Y}_t,M_t)=f_\theta(X_t,e(q),M_{t-1}).
$$

The text encoder $e$ runs when the query changes. The model can use the entire current image, with temporal attention restricted to observations through $t$. No target coordinates, initial mask, nonvisual event signal or future images enter the inference graph. The initial state is empty.

For appearance $i$, let $a_i$ be its onset and $T_i$ the time of the first emitted prediction that satisfies the semantic, spatial and evidence criteria in the [protocol](RESEARCH.md). An unmatched appearance has $T_i=+\infty$. The objective is to maximize the probability that $T_i-a_i$ lies within deadline $d$ on held-out distributions, subject to a false-alert constraint. This formulation permits abstention while charging missed appearances to recall.

Two failure modes can produce the same incorrect output. A representation may discard the distinguishing evidence, or a semantic head may fail to interpret evidence that remains accessible. The proposed training procedure intervenes on the representation to distinguish these cases.

## 2. Spatial representation and routing

### 2.1 Local features and coarse context

A shallow encoder maps $X_t$ to a spatial grid of features $F_t$. Each cell retains its coordinates and a mapping to source pixels. Regular pooling supplies an initial summary $C_t^0$ independent of the request. The learned hierarchy aggregates neighbouring cells into a conditional representation $C_t(q)$. Local residual features remain available to the localization head. The [representation study](HNET_ASSESSMENT.md) defines one-stage and recursive variants of this operation.

The coarse representation allows a decision about one region to depend on another. For a relational expression, an object outside the target box may determine which instance is correct. This motivates scoring the effect of merging a region on the prediction for the entire query.

### 2.2 Independent and conditional selection

For each candidate region $j$, the model estimates a discovery score $u_j$ from the current frame and a conditional score $v_j$ from the query, scene and memory.

$$
u_j=g_\theta(F_{t,j},C_t^0), \qquad
v_j=h_\theta(F_{t,j},C_t(q),e(q),M_{t-1}).
$$

A common set of candidate regions comes from a dense objectness map with local peak selection and class-independent box regression. Both branches score the same candidates. The discovery branch receives no query or temporal state. Its role is to retain plausible objects even when the conditional branch has learned a poor prior for a new category. Given $K$ available refinements and $r$ reserved slots, selection proceeds in two steps.

$$
D_t=\operatorname{Top}_{r}(u), \qquad
S_t=D_t\cup\operatorname{Top}_{K-r}\{v_j:j\notin D_t\}.
$$

Here the top operators return region indices. Candidate generation uses the same spatial suppression rule across variants. If fewer than $K$ distinct candidates remain, the model processes the available set and records its size. The limit applies to the union of regions on a frame. For simultaneous queries, the conditional ranking uses the maximum relevance score across queries and the discovery set is shared. The primary experiment uses one active query to isolate transfer from competition between queries. In training, hard selection passes gradients to the selected features. The auxiliary ranking losses train the conditional scorer directly, avoiding differentiation through the discrete index set.

Setting $r=0$ recovers purely conditional selection. Setting $r=K$ makes the selection independent of language and memory. Comparing these endpoints to an intermediate allocation tests whether preserving both routes improves recognition at fixed refinement count.

### 2.3 Grounded semantic prediction

For each selected region, a refinement network reads the original crop, the local residual, source coordinates and coarse context. The output heads predict region–text compatibility, box offsets and visibility. A separate presence head can reject the entire candidate set. A query-conditioned semantic embedding supports comparison against alternative descriptions without generating a caption.

Two semantic controls use identical regions. One scores region and text embeddings by cosine similarity. The other permits interaction between the query, candidate and neighbouring context. Their difference estimates the value of contextual reasoning after fixing candidate recall. The temporal event head consumes sequences of verified region observations and has a separate evaluation endpoint.

## 3. Supervision from the effect of compression

### 3.1 Matched interventions on a visual region

The proposed contribution is a training signal for estimating **the loss of query-relevant evidence caused by a local merge**. During training, a reference branch processes the same scene and query twice. In one pass it preserves the detail of region $j$. In the other it replaces that detail with the parent representation at the same coordinates. Other region selections, memory, query and prediction weights remain fixed. Holding those variables constant prevents an unrelated rerouting decision from dominating the comparison.

Let $L_{\mathrm{ground}}$ combine presence loss with semantic and localization losses on matched targets. Define the supervision target

$$
\Delta_j(q)=L_{\mathrm{ground}}(Y(q),\widehat{Y}^{\mathrm{merge}(j)}(q))
-L_{\mathrm{ground}}(Y(q),\widehat{Y}^{\mathrm{detail}(j)}(q)).
$$

A positive value indicates that removing detail increased prediction error. The reference branch uses a frozen checkpoint during each target-generation round. Gradients stop at $\Delta_j$. Sampling a subset of candidate regions bounds the number of additional training passes. All reference passes contribute to the training-cost accounting. Inference predicts the ranking from one observation.

This target estimates sensitivity of the reference model. If that model cannot recognize the target even with the detail available, the loss difference may be small. Independent class-agnostic objectness supervision and an uncompressed reference evaluation expose this limitation.

### 3.2 Paired descriptions of the same scene

A single query can reward generic visual salience. To test semantic selectivity, pair two annotated queries $q_a,q_b$ over the same image. A small region containing a printed symbol may matter for one query while a distant reference object determines another. For the same two regions, the desired ranking can therefore reverse with the description.

For a region whose absolute loss difference exceeds a prespecified noise margin $\epsilon$, let $z_j=\operatorname{sign}(\Delta_j(q_a)-\Delta_j(q_b))$. The pairwise loss is

$$
L_{\mathrm{pair}}=\operatorname{softplus}\left(-z_j[v_j(q_a)-v_j(q_b)]\right).
$$

A second ranking term $L_{\mathrm{region}}$ uses the same construction for two regions under a fixed query. This term aligns the learned ordering with the top-$K$ selection used at inference. The paired-query term alone could be satisfied by a query-specific bias applied to every region. Within-query ranking and held-out rank reversals provide controls for that shortcut.

Training pairs include attribute changes, spatial relations, paraphrases and absent targets. Paraphrases with equivalent support serve as consistency controls. Pairs below the noise margin supply no ranking target. The experiment records how frequently training examples qualify and how coverage varies with category and target size.

## 4. Temporal state and decision timing

Memory stores a bounded collection of appearance summaries, spatial estimates, visibility and last verification times. Current observations update matched slots. A visibility mask distinguishes a predicted location from a newly verified one. Slot eviction, scene cuts and long occlusions are explicit training conditions. An object can produce a prediction on its first observation without waiting for a track to form.

The temporal loss uses the first eligible observations after onset. Let $A_i$ contain up to the first three sampled frames in which target $i$ is visible. Let $c_t$ be a detached estimate of the delay from exposure to emission for the selected computation, obtained from development traces. For deadline $d$ and temperature $\tau>0$, define

$$
w_{it}=\sigma\left(\frac{d-(s_t-a_i)-c_t}{\tau}\right), \qquad
L_{\mathrm{early}}=\frac{1}{N}\sum_{i=1}^N
\frac{\sum_{t\in A_i}w_{it}\,\ell_{it}}{\max(1,|A_i|)}.
$$

Here $\ell_{it}$ is the target’s detection loss, including missed proposals through dense supervision. The fixed window limits the influence of track duration. Ordinary grounding loss still covers the full sequence. Appearances with no visible sample are counted in the evaluation and have no image-derived gradient.

This loss emphasizes early observations where a correct answer could still meet the deadline. It is a differentiable weighting of detection errors. The timing estimate remains fixed during backpropagation. Deployment measurements determine whether the resulting model responds sooner. The uniform-weight control uses the same three samples and matches the aggregate auxiliary loss scale.

## 5. Joint optimization and competing explanations

The proposed objective is

$$
\mathcal{L}=L_{\mathrm{ground}}+\lambda_o L_{\mathrm{object}}
+\lambda_r L_{\mathrm{region}}+\lambda_p L_{\mathrm{pair}}
+\lambda_e L_{\mathrm{early}}+\lambda_m L_{\mathrm{memory}}.
$$

Objectness uses class-independent location targets. Grounding uses binary log loss for presence, contrastive region–text alignment and box regression on matched instances. Memory supervision combines association and current visibility. Each component is averaged over eligible samples. Loss weights, region count, selection fraction, temperature and confidence thresholds are selected on development sessions before the final evaluation.

The training sequence first establishes visual grounding with objectness-based selection, then estimates merge effects and trains conditional selection, and finally introduces causal clips. A random subset of training regions outside the current top ranks receives intervention labels to limit selection bias. The model retains broad pretrained semantic features where compatible. The comparison records external teacher exposure, application-specific labels and all training stages. Both the intervention model and its controls receive identical source annotations. Additional teacher evaluations are charged explicitly.

The principal alternative explanation is that the model benefits from added supervision or a larger effective training budget. Controls therefore include a model trained with the same reference targets averaged over queries, shuffled query assignments and a conventional model allocated equal total training time. The [protocol](RESEARCH.md) distinguishes these tests from the comparison of complete systems.
