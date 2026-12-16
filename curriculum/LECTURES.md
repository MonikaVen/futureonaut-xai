# Futureonaut Academy — The Architecture of Intelligence

15 weeks · undergraduate · 6 ECTS · 2 h lecture + 2 h laboratory weekly · 100 h independent work.

Each lecture: 110 minutes of material plus 10 minutes for discussion. Each lab: 15 min prediction, 60 min guided experiments, 25 min independent verification, 20 min discussion/export. Use the browser laboratory and submit the listed evidence. Save each run before changing parameters; interpret all results as teaching-scale synthetic experiments.

Assessment: labs 30%, midterm 15%, capstone 35%, final 20%. For each lab, mark correct execution 25%, numerical reconstruction 25%, matched comparison 25%, and explanation/limitations 25%. Browser export is formative evidence, not tamper-proof grading.

Capstone: topic week 4, hypothesis week 6, baseline week 8, implementation week 10, results week 12, report week 14, defence week 15. Deliver repository, reproducible scripts, 4–6 page report and 10-minute defence.


## Week 01 — AI foundations

**Mission: First contact: rule or learning?**

### Learning objectives

- Define an agent, its observations, actions and performance measure.

- Compare handwritten and learned decision rules using held-out cases.

- Explain how a shift in the target can invalidate an apparently successful model.

### Lecture content

**Agents and environments (35 min)** — A rational agent selects actions based on observations and objectives. A rule maps observations to actions explicitly, whereas a learned policy estimates that mapping from data. Classifying a state is a simplified agent decision, not autonomy. Discuss observable versus hidden state, and distinguish supervised learning from reinforcement learning.

**Learning and evidence (40 min)** — A logistic classifier computes p=1/(1+exp(-w·x)); training adjusts weights using labelled examples. A fixed rule uses only one feature. Accuracy is correct decisions / all decisions. A held-out set estimates performance under the sampled conditions, not every future environment.

**Scientific reasoning and ethics (35 min)** — Distinguish a hypothesis, an observation and a conclusion. Ask whether a rule is interpretable, whether its decision is justified, and who is harmed by errors. Model shift can be a changed input distribution or changed relationship between input and target. The experiment changes the latter.

**Worked example:** A handwritten rule sees x=0.1 and predicts positive when x>0. A two-feature decision with x=0.1, y=-0.7 and target x+y>0.15 instead predicts negative. Discuss why additional observations can matter.

**Discussion:** Ask students to identify observation, policy and goal in a thermostat, then in a learning robot.

### Guided laboratory (120 min)

1. Before running, predict which agent will use both features more effectively. Run seed 42, rule threshold 0, target shift 0; inspect the learned weights and held-out predictions. Export evidence A.

2. Keep the seed fixed and vary the rule threshold. Record the two accuracies, then change target shift from 0 to 0.6 without retraining. Export evidence B and explain which assumptions changed.

3. Repeat with seeds 7 and 19; report mean accuracy for each agent. Explain why a rule can still be preferable when data are scarce or constraints must be explicit.

**Submission:** Two traces, a 3-seed table, and a 150-word evidence-based recommendation.

**Checkpoint:** Identify the held-out records and explain why shift is not evidence that the optimiser failed.

**Implementation scope:** Binary logistic decision policy versus a fixed rule; synthetic data; not a general autonomous agent.

### Readings and discussion questions

- [Turing (1950), Computing Machinery and Intelligence](https://doi.org/10.1093/mind/LIX.236.433) — What is the difference between behavioural evidence and internal mechanism?

- [Rosenblatt (1958), The perceptron](https://pubmed.ncbi.nlm.nih.gov/13602029/) — How can learning replace a manually specified rule?


## Week 02 — Mathematical optimisation

**Mission: Escape the loss landscape**

### Learning objectives

- Compute a derivative and update a parameter.

- Predict stability of gradient descent on a quadratic.

- Differentiate global norm clipping and component clipping.

### Lecture content

**Vectors and derivatives (35 min)** — Review dot products, matrix dimensions, scalar derivatives and the chain rule. For L(x)=a x², the derivative is 2ax. A gradient points toward steepest local increase; negative gradient descent moves in the opposite direction.

**Optimisation (40 min)** — The update x_next=x−η2ax gives x_next=(1−2aη)x. Convergence for a>0 requires |1−2aη|<1. Too-large steps oscillate or diverge. In higher dimensions curvature varies by direction.

**Gradient clipping (35 min)** — For g≠0, global L2 clipping multiplies the whole vector by min(1,c/||g||). Value clipping limits each component separately. Clipping is not a proof of convergence and can slow progress; use the neural lab for multi-parameter examples.

**Worked example:** L=x², x=4, η=0.1: g=8 and x_next=3.2, so L falls from 16 to 10.24. If cap=2, x_next=3.8. For g=(6,8), norm=10 and cap=5, global clipping returns (3,4).

**Discussion:** Have students predict the sign and magnitude of each next iterate before displaying it.

### Guided laboratory (120 min)

1. Compute the first update by hand for x=4, curvature=1 and rate=0.1. Run with clipping disabled and compare the first event.

2. Try rate 0.8 then 1.2 with curvature 1; use the loss plot to classify convergence versus divergence. Set clip=2 and repeat the unstable case. Record update sizes and avoid claiming clipping guarantees convergence.

3. In week 7 model builder, compare identical initial weights with no clipping versus norm clipping at 0.01; reconstruct one parameter update.

**Submission:** Two exported traces, manual update calculation and stability derivation.

**Checkpoint:** Explain why |1−2aη|<1 and why a small clipped step does not ensure the global optimum.

**Implementation scope:** Scalar quadratic optimisation; original v0.4 vector clipping and neural lab retained.

### Readings and discussion questions

- [Pascanu, Mikolov & Bengio (2013), On the difficulty of training recurrent neural networks](https://proceedings.mlr.press/v28/pascanu13.html) — Why is gradient norm clipping introduced?

- [Kingma & Ba (2015), Adam](https://arxiv.org/abs/1412.6980) — How do adaptive steps differ from fixed learning rates?


## Week 03 — Search and reasoning

**Mission: Navigate the unknown**

### Learning objectives

- Represent a problem as states, transitions, goal and cost.

- Compare BFS and A* with an admissible heuristic.

- Construct a proof using Horn-rule forward chaining.

### Lecture content

**State-space search (35 min)** — Nodes represent states and edges allowed transitions. BFS visits in nondecreasing depth and finds shortest paths in unit-cost graphs. A frontier contains discovered states not yet expanded. Complexity depends on branching factor and depth.

**Heuristics (40 min)** — A* prioritises f=g+h, where g is path cost and h estimates remaining cost. Manhattan distance is consistent on a four-neighbour unit-cost grid. With weight 1 the search is optimal under these assumptions. Weighted A* with weight>1 is not generally guaranteed optimal.

**Symbolic inference (35 min)** — A Horn rule A and B imply C fires only when both premises are known. Repeat until no new facts can be derived. Failure to derive C is not evidence of not-C. Compare explicit proof with numerical model predictions.

**Worked example:** For state (2,1) and goal (5,4), Manhattan h=6. If g=4 then A* f=10. With sensor and power facts, infer ready, then inspect. With power absent, neither derived fact follows.

**Discussion:** Draw a four-neighbour graph, then let students execute FIFO and priority queues by hand.

### Guided laboratory (120 min)

1. Run BFS on the obstacle maze. Replay expansion events and record path length and number of expanded states.

2. Switch to A* weight 1 on the same maze; compare path cost and expansions. Try weight 2, then open maze; explain why fewer expansions may trade off with guarantees.

3. Inspect the final logic events with both premises present. Remove the power premise and reconstruct which rules can fire. Write a new Horn rule on paper and derive its conclusion or explain why it cannot be derived.

**Submission:** BFS/A* evidence comparison, grid path, and a manually justified proof.

**Checkpoint:** Check equal BFS/A* cost at weight 1; explain why a heuristic is not proof.

**Implementation scope:** Unit-cost grid search and finite Horn rules, not a general theorem prover.

### Readings and discussion questions

- [Hart, Nilsson & Raphael (1968), A formal basis for the heuristic determination of minimum cost paths](https://doi.org/10.1109/TSSC.1968.300136) — Under what assumptions is A* optimal?


## Week 04 — Supervised learning

**Mission: Teach the machine**

### Learning objectives

- Fit a least-squares model and interpret residuals.

- Explain logistic classification and threshold selection.

- Compute accuracy, precision and recall on held-out data.

### Lecture content

**Regression (35 min)** — A regression model predicts a continuous response. Linear least squares minimises Σ(y−w·x)²; the normal equations solve ΦᵀΦw=Φᵀy when full rank. Residuals are observed minus predicted. A slope describes association, not causal effect.

**Classification (40 min)** — Logistic regression models p(y=1|x)=σ(w·x), trained here with binary cross-entropy gradients. Changing the decision threshold affects decisions but not the learned weights. A nonlinear MLP can represent more complex boundaries.

**Evaluation (35 min)** — Precision=TP/(TP+FP), recall=TP/(TP+FN); accuracy is not adequate under all costs or class imbalance. Use separate train and validation/test data and fit preprocessing only on training examples. For zero denominators the lab reports 0 by convention.

**Worked example:** For points (0,1),(1,3),(2,5), least squares gives intercept 1 and slope 2. A classifier with TP=12, FP=3, FN=8 has precision 0.8 and recall 0.6.

**Discussion:** Ask when a missed positive is more costly than a false positive; use a hypothetical safety sensor.

### Guided laboratory (120 min)

1. Run zero noise and verify fitted coefficients approximately [1,2]. Increase noise to 0.5; identify three residuals in the exported trace and manually compute their squares.

2. Keep the seed fixed. Compare classification thresholds 0.2, 0.5 and 0.8. Record confusion matrices, precision and recall; choose a threshold if missing a positive costs more than a false alarm.

3. Open week 7 and train a small MLP on AND and XOR. Explain why the regression and classification objectives differ; do not compare training accuracy to held-out regression MSE.

**Submission:** Regression residual calculations, threshold table and one model-builder trace.

**Checkpoint:** Justify threshold choice in terms of consequences rather than accuracy alone.

**Implementation scope:** Least squares and logistic classifier in browser; MLP training in week 7.

### Readings and discussion questions

- [Cortes & Vapnik (1995), Support-vector networks](https://doi.org/10.1007/BF00994018) — How does the margin provide an alternative to probabilistic classification?

- [Rumelhart, Hinton & Williams (1986), Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0) — How are hidden representations learned?


## Week 05 — Unsupervised learning

**Mission: Discover hidden patterns**

### Learning objectives

- Run k-means and reconstruct one assignment and centroid update.

- Project centered data onto a principal component.

- Distinguish clustering from labelled classification.

### Lecture content

**Clustering (35 min)** — Unsupervised learning uses structure in inputs without target labels. K-means alternates nearest-centroid assignment and mean updates to reduce within-cluster squared distance. It assumes Euclidean geometry and can converge to local solutions. Feature scaling and initialization matter.

**Representation and PCA (40 min)** — Center the data and form covariance C=XᵀX/n. The largest eigenvector maximises projected variance under unit norm. The rank-one representation z=(x−μ)·v is compressed; reconstruct x_hat=μ+zv. Explained variance is not classification accuracy.

**Model choice (35 min)** — The inertia generally falls as k rises; selecting k only by inertia leads toward trivial clusters. Assess stability over seeds, domain meaning and reconstruction loss. PCA is a linear latent representation; autoencoders can represent nonlinear structure.

**Worked example:** Points (0,0),(2,0) assigned to one cluster yield centroid (1,0) and inertia 2. Project x=(2,1) onto v=(1,0) with μ=(0,0): z=2 and x_hat=(2,0).

**Discussion:** Explain why high explained variance need not preserve a rare but important class.

### Guided laboratory (120 min)

1. Run k=3 and noise=0.5; inspect centroid updates. Calculate squared distance of one point to each centroid from a trace event and check its assignment using the preceding centroids.

2. Compare k=2,3,4 with the same seed and noise; tabulate final inertia. Repeat at noise=2 and explain cluster overlap and why inertia alone is insufficient.

3. Inspect the PCA final event: use the centered coordinates and axis to reconstruct one point. Report variance fraction and reconstruction error; compare three seeds.

**Submission:** Inertia table, one centroid calculation and one PCA reconstruction.

**Checkpoint:** Explain why a projected point loses information perpendicular to the principal axis.

**Implementation scope:** 2D k-means and exact rank-one PCA; no learned autoencoder.

### Readings and discussion questions

- [MacQueen (1967), Some methods for classification and analysis of multivariate observations](https://projecteuclid.org/euclid.bsmsp/1200512992) — What objective drives centroid updates?

- [Jolliffe & Cadima (2016), Principal component analysis: a review](https://doi.org/10.1098/rsta.2015.0202) — What does maximum variance mean and what does it not mean?


## Week 06 — Model evaluation and generalisation

**Mission: Trust the prediction**

### Learning objectives

- Separate training, validation and final testing roles.

- Diagnose underfitting and overfitting.

- Explain ridge regularisation and data leakage.

### Lecture content

**Generalisation (35 min)** — Training error estimates fit to observed examples. Validation data support model selection; a separate test set is needed for an unbiased final evaluation. High capacity can fit noise as well as signal. The bias–variance trade-off describes expected error under sampling.

**Complexity (40 min)** — Polynomial basis functions allow nonlinear curves while remaining linear in weights. The browser uses Chebyshev features to improve conditioning. Higher degree increases capacity; ridge adds λ||w||² to penalise large coefficients (including intercept here).

**Experimental design (35 min)** — Hold the dataset and seed fixed when changing degree. Plot training and validation MSE, choose a degree on validation, and then evaluate a fresh test sample in your Python extension. Repeated validation tuning can overfit validation too.

**Worked example:** If degrees 1,3,9 have validation MSE 0.9,0.2,0.6 and train MSE 0.8,0.1,0.01, choose degree 3; the values are hypothetical, not measured results.

**Discussion:** Have students design a train/validation/test protocol and identify leakage examples.

### Guided laboratory (120 min)

1. Run maximum degree 12, noise 0.5, ridge 0; step through degrees and write down both errors. Identify the degree with minimum validation error.

2. Compare ridge 0.1 on the same sample and then increase noise. Plot errors by degree using the exported JSON and explain changes; do not assume every seed exhibits overfitting.

3. Repeat seeds 7 and 19; report median and range of selected degrees. In Python generate a fresh independent test set, select on validation only, then evaluate once.

**Submission:** Degree/error table for three seeds and an independent Python test evaluation.

**Checkpoint:** Explain why minimum training error is not sufficient and why the test split cannot be used for selection.

**Implementation scope:** Training and validation only in the browser; fresh test evaluation assigned as exercise.

### Readings and discussion questions

- [Geman, Bienenstock & Doursat (1992), Neural networks and the bias/variance dilemma](https://doi.org/10.1162/neco.1992.4.1.1) — How does sampling variation affect expected prediction error?


## Week 07 — Neural networks

**Mission: Inside the neural brain**

### Learning objectives

- Construct an MLP and count parameters.

- Reconstruct a forward pass and one backpropagation update.

- Explain nonlinear capacity and the role of clipping.

### Lecture content

**Network computation (35 min)** — Each dense layer computes z=W a+b and a=f(z). Composing linear layers gives an affine map, so nonlinear activations are necessary for nonlinear decision boundaries. A layer with n inputs and m outputs has m(n+1) parameters.

**Backpropagation (40 min)** — The chain rule propagates loss derivatives backwards: δ_l=(W_nextᵀ δ_next)⊙f′(z_l), and ∂L/∂W=δ aᵀ for one example. Full-batch gradients average examples. The builder uses MSE with sigmoid output, not cross-entropy.

**Interventions (35 min)** — Change one variable at a time: architecture, learning rate, activation or clipping. Identical seeds are reproducible but different architecture shapes imply different initial arrays. For clipping compare identical networks and exactly one update.

**Worked example:** For a=(1,2), w=(0.5,-0.25), b=0.1, z=0.1 and sigmoid(z)≈0.525. A 2–4–1 network has 4×3+1×5=17 parameters. With g=0.3 and η=0.2, w=0.5 becomes 0.44.

**Discussion:** Explain why stacking linear layers without activations does not solve XOR.

### Guided laboratory (120 min)

1. Open the embedded builder; train a zero-hidden-layer model on XOR with 1000 epochs, rate 1 and seed 42. Save its result.

2. Build [2,4,1] with tanh and sigmoid output, matching the training budget. Replay prediction, inspect a neuron and manually verify z and activation. Export evidence.

3. Run the paired clipping challenge with norm cap 0.01. Calculate the applied update from the trace, compare to no clipping and explain why success on four training points is not generalisation.

**Submission:** Two saved architecture runs, one neuron calculation, clipping evidence and reflection.

**Checkpoint:** Demonstrate the difference between parameter count, expressivity and empirical convergence.

**Implementation scope:** Integrated v0.4 model builder; zero to three hidden layers, Boolean datasets, live worker training.

### Readings and discussion questions

- [Rumelhart, Hinton & Williams (1986), Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0) — How is the hidden-layer gradient computed?

- [Glorot & Bengio (2010), Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) — How can activation saturation and initialization affect gradient flow?


## Week 08 — Computer vision

**Mission: Machine vision laboratory**

### Learning objectives

- Reconstruct a CNN-style convolution response.

- Predict feature-map dimensions from padding and stride.

- Describe pooling and translation sensitivity.

### Lecture content

**Pixels and filters (35 min)** — An image is a tensor of intensity values. CNNs apply a local kernel at many spatial positions, sharing weights. In common DL libraries convolution is cross-correlation: sum elementwise products without flipping the kernel.

**Feature maps (40 min)** — For input width N, kernel K, padding P and stride S, output width is floor((N+2P−K)/S)+1. Edge filters respond strongly to intensity transitions; blur averages neighbourhoods. ReLU removes negative responses.

**Spatial representation (35 min)** — Max pooling summarises a neighbourhood and reduces resolution, potentially losing location information. Stacked learned kernels can capture hierarchical features; the lab uses fixed kernels, not learned CNN weights. Discuss distribution shift in lighting and scale.

**Worked example:** For patch [[0,0,1],[0,0,1],[0,0,1]] and Sobel-x kernel [[-1,0,1],[-2,0,2],[-1,0,1]], response=4. A 7×7 image, 3×3 kernel, pad 1 and stride 2 yields 4×4 output.

**Discussion:** Invite students to predict which edge orientation will activate each kernel.

### Guided laboratory (120 min)

1. Run vertical edge with edge_x, stride 1, padding 0; step through one response and compute the nine products. Compare edge_y with same image.

2. Switch to horizontal and checkerboard patterns; compare edge and blur kernels. Predict dimensions for stride 2 and padding 1 before running.

3. Inspect ReLU and max-pooling event. Manually calculate one 2×2 pool cell and identify information lost. In Python design a custom 3×3 kernel and test on the same image.

**Submission:** One kernel computation, shape table and pooling result.

**Checkpoint:** Verify the response and dimensions independently; explain why a fixed edge filter is not a trained CNN.

**Implementation scope:** Actual cross-correlation, ReLU and max pooling with fixed kernels; no CNN training.

### Readings and discussion questions

- [LeCun et al. (1998), Gradient-based learning applied to document recognition](https://doi.org/10.1109/5.726791) — Why do local receptive fields and weight sharing matter?

- [Krizhevsky, Sutskever & Hinton (2012), ImageNet classification with deep convolutional neural networks](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) — How did data and computation influence CNN performance?


## Week 09 — Sequential modelling: RNN, LSTM and TCN

**Mission: Memory through time**

### Learning objectives

- Unroll recurrent dynamics and reconstruct a BPTT gradient.

- Explain LSTM gates, causal convolutions, dilation and residual paths.

- Calculate a TCN receptive field and test absence of future leakage.

### Lecture content

**Recurrent memory (30 min)** — A recurrent unit computes h_t=tanh(w h_(t−1)+x_t). Parameters are reused over time. LSTM adds a cell state and input, forget and output gates; GRU uses fewer gates. Both regulate information flow.

**BPTT (30 min)** — For L=½(h_T−1)², ∂L/∂h_(t−1)=w(1−h_t²)∂L/∂h_t. Products of derivatives may shrink or grow. Saturation can reduce gradients even with large recurrent weights.

**Temporal convolutional networks (50 min)** — Causal convolution computes z[t]=Σ_j w[j] x[t−jd], with zero left padding. Dilation d spaces taps; stacking layers increases history. For m convolutions per block and dilations d_b, R=1+m(k−1)Σ_b d_b. For d_b=2^b, R=1+m(k−1)(2^B−1). Residual additions preserve an identity path. TCN positions can be computed in parallel within a layer; recurrence depends on the previous state. Finite structural history is not proof of effective learned memory.

**Worked example:** RNN: w=0.5, h0=0, x1=0.2 gives h1≈0.1974. TCN: k=2, d=2, w=(0.5,0.5), x=(1,2,3,4) gives z[2]=0.5×3+0.5×1=2. Three dilations 1,2,4 give R=8 (one convolution per block).

**Discussion:** When is a bounded history sufficient? Contrast structural receptive field and learned memory.

### Guided laboratory (120 min)

1. RNN mode: length 8, w=0.5, impulse 0.2. Calculate two hidden states. Compare lengths 4,8,16 and weights 0.5,1,1.5. Inspect BPTT and verify dL/dw using finite differences in Python. Sketch how LSTM gates can retain state.

2. TCN mode: length 24, k=2, blocks=3, one convolution/block, linear activation, residual off. Compare dilation off/on. Predict receptive fields 4 and 8; inspect tap indices, impulse responses and dependency matrix. Change to two convolutions/block and predict R=15. Repeat with residual on.

3. Replay the causality check: the input at probe+1 changes, but outputs through the probe must not. Compare fixed RNN and TCN impulse responses; explain finite versus recurrent history. Use the Python sequence.tcn API to verify a layer and vary a kernel/dilation with temporal_convolution.

**Submission:** RNN derivative check; TCN receptive-field table, one tap calculation, causality evidence and an explanation of RNN/LSTM/TCN trade-offs.

**Checkpoint:** Derive R for both one and two convolutions/block; verify zero prefix error and distinguish structural dependency from predictive accuracy.

**Implementation scope:** Scalar RNN and BPTT plus single-channel fixed-kernel TCN; LSTM discussed, not trained. Neither TCN nor RNN impulse comparison is a forecasting benchmark.

### Readings and discussion questions

- [Hochreiter & Schmidhuber (1997), Long short-term memory](https://pubmed.ncbi.nlm.nih.gov/9377276/) — How does the cell state help gradient flow?

- [Pascanu et al. (2013), On the difficulty of training recurrent neural networks](https://proceedings.mlr.press/v28/pascanu13.html) — Why do Jacobian products matter?

- [Bai, Kolter & Koltun (2018), An empirical evaluation of generic convolutional and recurrent networks for sequence modeling](https://arxiv.org/abs/1803.01271) — Why combine causal dilation and residual blocks?

- [van den Oord et al. (2016), WaveNet](https://arxiv.org/abs/1609.03499) — How do dilated causal convolutions support generation?


## Week 10 — Attention and Transformers

**Mission: Become the Transformer**

### Learning objectives

- Calculate scaled dot-product attention and softmax.

- Explain parallel heads, causal masking and residual connections.

- Distinguish attention matrices from complete Transformer behaviour.

### Lecture content

**Attention (35 min)** — Queries represent what a position seeks, keys what other positions offer and values what is aggregated. Scores QKᵀ/√d are row-normalised with softmax; dividing by √d limits scale growth. Weighted sums of value vectors construct outputs.

**Multi-head and masking (40 min)** — Heads use separate projections in a full Transformer. The lab partitions four features into 1, 2 or 4 heads with identity projections. A causal mask prohibits attention to future positions. Concatenate head outputs and add a residual X; actual Transformers also include learned output projections, layer norm and feed-forward layers.

**Architecture and interpretation (35 min)** — Positional information is needed to distinguish order in many Transformer designs. Attention weights describe one mechanism, not a complete explanation of model decisions. Compare encoder, decoder and cross-attention; distinguish training and autoregressive generation.

**Worked example:** For q=(1,0), keys (1,0),(0,1), scores=(1/√2,0). Softmax weights≈(0.670,0.330). Values (2,0),(0,4) yield output≈(1.340,1.321).

**Discussion:** Have the class manually mask the second key and recompute the first query output.

### Guided laboratory (120 min)

1. Run heads=1, causal=false, query=1. For the first query calculate one score, normalise the row and reproduce one output feature.

2. Enable causal mask. Verify zeros above diagonal and row sums equal 1; explain why this prevents future-position attention in a decoder.

3. Compare heads 1,2,4 and query=2. Inspect all head matrices and the residual result; explain how splitting features changes interactions. In Python implement learned Q/K/V projections and compare to identity projections.

**Submission:** Manual attention output, causal mask check and head comparison.

**Checkpoint:** Show one softmax row sums to 1, and verify a masked position has probability zero.

**Implementation scope:** Identity split multi-head attention, masking and residual; not a trained Transformer.

### Readings and discussion questions

- [Vaswani et al. (2017), Attention is all you need](https://arxiv.org/abs/1706.03762) — How do multi-head attention and residual blocks fit together?

- [Jain & Wallace (2019), Attention is not explanation](https://aclanthology.org/N19-1357/) — Why should attention weights not be treated as complete attribution?


## Week 11 — Generative models

**Mission: Build a tiny language model**

### Learning objectives

- Estimate conditional token probabilities from counts.

- Explain autoregression, temperature and top-k.

- Distinguish a bigram model from a neural language model.

### Lecture content

**Language modelling (35 min)** — The chain rule factors P(tokens)=∏P(token_t|previous tokens). A bigram approximates the conditional using only the preceding token. Add-one smoothing avoids zero observed counts. Neural LMs learn distributed representations and longer contexts.

**Sampling (40 min)** — For logits z, temperature T>0 gives softmax(z/T). Lower temperature concentrates mass and higher temperature flattens it. Top-k discards all but k largest probabilities then renormalises. A random draw samples from the categorical distribution.

**Evaluation and risks (35 min)** — Perplexity is exp(mean negative log-likelihood) on a held-out corpus. Generation fluency is not factual accuracy; memorisation, exposure bias and hallucinations matter. The synthetic corpus is tiny and does not model real language competence.

**Worked example:** Suppose smoothed next-token counts are (4,2,1). At T=1, probabilities=(4/7,2/7,1/7). A draw 0.7 selects the second token in that order. Top-k=1 always selects the first.

**Discussion:** Ask which context information a bigram discards; contrast with decoder attention.

### Guided laboratory (120 min)

1. Run start=the, temperature 1, top-k 5. Inspect counts, probabilities and random draw; reconstruct the sampled token using cumulative probabilities.

2. Compare temperatures 0.3,1,2 with same seed and top-k; compare first-step entropy. Then set top-k=1 and explain determinism despite changing seeds.

3. Change start token and generate 12 tokens across three seeds. Identify repeated patterns and limitations. Implement held-out bigram negative log-likelihood in Python using a separate toy sentence.

**Submission:** Three generated sequences, probability/entropy table, one hand-computed categorical sample and perplexity calculation.

**Checkpoint:** Explain why a likely token is not necessarily a true statement and why a bigram cannot use long context.

**Implementation scope:** Add-one smoothed bigram language model, not an LLM; no neural generation claims.

### Readings and discussion questions

- [Bengio et al. (2003), A neural probabilistic language model](https://www.jmlr.org/papers/v3/bengio03a.html) — Why do distributed word representations address sparse n-grams?

- [Holtzman et al. (2020), The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751) — How do decoding strategies affect text generation?


## Week 12 — Knowledge and reasoning

**Mission: Evidence detective**

### Learning objectives

- Compute TF-IDF and cosine similarity.

- Distinguish retrieved evidence from a supported conclusion.

- Detect contradictory sources and abstain when evidence is absent.

### Lecture content

**Retrieval (35 min)** — Index a collection with tokenised terms. TF-IDF combines term frequency with inverse document frequency. Cosine similarity normalises vector lengths. This lexical model can miss paraphrases and overvalue keyword matches.

**Knowledge grounding (40 min)** — Retrieval-augmented generation combines retrieval with a generative model conditioned on evidence. A faithful system must separate sources, claims and confidence. The lab retrieves documents and concatenates cited extracts, rather than performing neural RAG.

**Evidence quality (35 min)** — An authoritative-looking citation can be irrelevant or wrong. Compare provenance, date, agreement and coverage. Contradictions require investigation; no matching evidence should lead to abstention rather than unsupported synthesis.

**Worked example:** For query vector (1,1) and document vectors (2,0),(1,1), cosine scores are 1/√2 and 1. Ranking is not a truth test; two top documents may contradict each other.

**Discussion:** Have students classify examples as direct support, contradiction, unrelated or insufficient.

### Guided laboratory (120 min)

1. Query “mars rover battery capacity” with k=2 and threshold 0.1. Inspect ranking scores and selected extracts. Identify the two different capacity claims if returned.

2. Set k=1 then 4. Explain the effect on coverage and conflicting sources. Change query to “quantum telescope” and verify abstention; lower threshold without accepting zero-score matches.

3. Write an evidence table with claim, source ID, supporting quotation and uncertainty. Reformulate the query to “europa antenna” and check relevance; discuss how a neural RAG answer could still misrepresent evidence.

**Submission:** Two retrieval traces, conflict analysis and a grounded answer that cites source IDs.

**Checkpoint:** A claim must be directly supported or marked uncertain; abstention is a valid result.

**Implementation scope:** Fictional 4-document corpus, TF-IDF and extractive citations; no external retrieval or LLM.

### Readings and discussion questions

- [Salton & Buckley (1988), Term-weighting approaches in automatic text retrieval](https://doi.org/10.1016/0306-4573(88)90021-0) — Why distinguish common terms from discriminative ones?

- [Lewis et al. (2020), Retrieval-augmented generation for knowledge-intensive NLP tasks](https://arxiv.org/abs/2005.11401) — How does retrieval complement parametric memory?


## Week 13 — Reinforcement learning

**Mission: Train an autonomous explorer**

### Learning objectives

- Specify states, actions, rewards and terminal states.

- Compute a Q-learning update.

- Compare exploratory training and greedy evaluation.

### Lecture content

**MDP (35 min)** — An agent observes state, takes action, receives reward and transitions. Discounted return is Σγ^t r_t. A Markov state summarises information needed for transition and reward prediction. In the chain world, movement is deterministic and state is a location.

**Q-learning (40 min)** — The off-policy update Q(s,a)←Q+α[r+γ max_a′ Q(s′,a′)−Q]. Terminal transitions have no next-state bootstrap. Epsilon-greedy chooses a random action with probability ε, otherwise a greedy action. Exploration is needed to discover better returns.

**Reward design (35 min)** — Reward shaping affects behaviour, and misspecified reward can incentivise undesired strategies. Compare training returns with a separate greedy rollout, not just accumulated reward. Finite training does not prove convergence.

**Worked example:** If Q(s,a)=0.4, r=0.2, γ=0.9, max Q(s′)=0.5 and α=0.3, target=0.65 and Q_new=0.475. For a terminal next state, target=0.2 instead.

**Discussion:** Contrast an exploratory action chosen randomly with the final greedy policy.

### Guided laboratory (120 min)

1. Run ε=0, γ=0.9 and 100 episodes. Inspect ties and first updates; record greedy goal achievement.

2. Repeat with ε=0.3, same seed; calculate one TD target and update from the trace. Compare policy and greedy path.

3. Change step cost and discount factor; repeat three seeds and compare goal achievement and greedy steps. Explain training randomness versus greedy evaluation and why exploration can hurt immediate return.

**Submission:** Q-table update calculation, three-seed policy comparison and reward-design reflection.

**Checkpoint:** Verify terminal target equals reward and explain why training return differs from evaluation return.

**Implementation scope:** Tabular Q-learning in a six-state deterministic chain; not deep RL.

### Readings and discussion questions

- [Watkins & Dayan (1992), Q-learning](https://doi.org/10.1007/BF00992698) — What assumptions are required for convergence?

- [Mnih et al. (2015), Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236) — How does replacing a Q-table with a network change the problem?


## Week 14 — World models

**Mission: Imagine before acting**

### Learning objectives

- Fit action-conditioned dynamics from transitions.

- Use predicted rollouts to select actions and replan.

- Measure prediction error and control performance under model shift.

### Lecture content

**Predictive dynamics (35 min)** — A world model predicts the next state conditioned on current state and action, s_next=f(s,a). Fit parameters from transitions. Unlike a policy that maps state to action directly, a model can be used to simulate hypothetical actions. A learned model can be wrong.

**Planning (40 min)** — Model predictive control evaluates candidate sequences under predicted dynamics, selects the best first action, observes the true next state and replans. The lab learns scalar affine dynamics with least squares and enumerates actions −1,0,1 over up to four planning steps.

**Latent models and robustness (35 min)** — Modern world models learn compressed representations and dynamics, including stochastic latent variables, uncertainty and imagination. Multi-step errors can compound; prediction accuracy is not identical to control success. Test on matched and shifted dynamics, and discuss model-free baselines.

**Worked example:** Given s=1, u=1, a=0.85, b=0.7, c=0.1, forecast=1.65. If action effectiveness falls to 0.3, actual next state=1.16; absolute prediction error=0.49.

**Discussion:** Compare imagining a trajectory, executing an action, observing a state and replanning.

### Guided laboratory (120 min)

1. Run shift=1, noise=0, horizon=8. Compare fitted coefficients with actual a=0.85, b=0.7, c=0.1. Inspect imagined candidates and chosen action.

2. Change shift to 0.3 while keeping model-training data fixed. Compare mean one-step error and target error; explain why feedback can partially correct a wrong model.

3. Compare planning lookahead 1 versus 4 at fixed rollout duration 8; then vary duration 4,8,12 and model noise. Use the existing Python LinearWorldModel to perform open-loop multistep forecasts, and contrast with browser receding-horizon planning.

**Submission:** Matched/shifted traces, coefficient check and error table; compare open-loop with replanning.

**Checkpoint:** Distinguish model predictions from observed simulated states and explain one limitation of linear dynamics.

**Implementation scope:** Learned scalar dynamics and receding-horizon search; no learned latent neural model or uncertainty estimator.

### Readings and discussion questions

- [Ha & Schmidhuber (2018), World models](https://arxiv.org/abs/1803.10122) — Why learn a compact representation of environment dynamics?

- [Hafner et al. (2020), Dream to control: learning behaviors by latent imagination](https://arxiv.org/abs/1912.01603) — How does latent imagination support model-based RL?

- [Hafner et al. (2023), Mastering diverse domains through world models](https://arxiv.org/abs/2301.04104) — What does cross-domain evaluation add?


## Week 15 — Agentic and trustworthy AI

**Mission: Mission control**

### Learning objectives

- Separate planning, tool selection and permission enforcement.

- Audit simulated tool decisions and test denial paths.

- Explain oversight, evidence integrity and limitations of agent evaluations.

### Lecture content

**Agent loop (35 min)** — A tool-using agent observes a task, proposes an action, receives a tool result and updates its state. An LLM can propose tools but must not be the sole authorisation mechanism. The lab uses deterministic task plans, not an LLM.

**Trust boundaries (40 min)** — A permission gate checks an allowlist and explicit approval before side effects. Default deny unknown tools; read-only and mutating actions differ. Untrusted instructions must not grant permissions. Real systems also require scoped identities, expiry, isolation, input validation and independent enforcement.

**Evaluation and governance (35 min)** — Audit event order, decision, inputs and results. Distinguish trace fidelity from proof of safety. Test normal and denied paths, inspect limitations, and consider privacy and accountability. A toy audit cannot prove real-world compliance. Finish with project presentation.

**Worked example:** A read-only sensor request is allowed; update_setting requires explicit approval; export_private is always denied. Approval for a setting does not authorise a different tool.

**Discussion:** Ask students to design a least-privilege policy and identify an untrusted tool result.

### Guided laboratory (120 min)

1. Run inspect task, approval=false. Verify both read-only tools are allowed and no simulated writes occur.

2. Run maintain with approval=false then true. Compare decisions, denied actions and simulated writes; identify exactly which action required approval.

3. Run untrusted task with approval=true. Verify unknown_tool and export_private remain denied; inspect the audit. Propose three additional permission tests and present your capstone evidence.

**Submission:** Three policy traces and a threat/mitigation table; capstone report and demo.

**Checkpoint:** Show that a denied tool has no side effect and that approval does not grant arbitrary tool access.

**Implementation scope:** Deterministic simulated tool policy; no network, shell, actual permissions, LLM or external side effects.

### Readings and discussion questions

- [Yao et al. (2023), ReAct: synergizing reasoning and acting in language models](https://arxiv.org/abs/2210.03629) — How are actions interleaved with reasoning and observations?

- [Ouyang et al. (2022), Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — Why is instruction following not equivalent to reliable authorisation?

- [NIST AI Risk Management Framework (2023; supplementary standard)](https://doi.org/10.6028/NIST.AI.100-1) — How do Govern, Map, Measure and Manage connect to evaluation?

## Advanced study

See [ADVANCED_LABS.md](ADVANCED_LABS.md) for the 21 additional configurable laboratories, 63 exercises, scope and readings. The 15 core missions remain a 6 ECTS course.
