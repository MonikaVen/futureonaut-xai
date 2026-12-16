# Futureonaut XAI v0.6 — Advanced laboratory guide

The 15 core missions remain a 6 ECTS course. Select optional advanced labs for independent study or a follow-on semester. Every lab uses synthetic data and recorded numerical computations; there are no validated student outcome claims.

Install `pip install -e ".[advanced]"`, then run `python -m futureonaut_xai.advanced --list`. Each run exports JSON and a self-contained HTML trace viewer. In the academy advanced catalogue, change parameters to generate a matching CLI command, execute it in Python, and import the JSON. Bayes and a noiseless optimizer subset also run live in the browser.

For each exercise: write a hypothesis, run the default, change one setting, compare traces, reconstruct at least one operation, and document limitations. Use the same seed and held-out data when comparing configurations.

## Week 2 — Bayesian Detective and differentiable computation

Bayes: posterior ∝ likelihood × prior. Bernoulli MLE maximises data likelihood; MAP adds a Beta prior. Entropy measures uncertainty, cross-entropy adds mismatch, KL is their difference. Reverse-mode differentiation traverses a DAG backwards and sums gradient contributions at shared nodes.

**Implementation scope:** NumPy; scalar autodiff subset, not a tensor framework.

**Run:** `python -m futureonaut_xai.advanced probability`

**Parameter choices:** `{"seed": [42, 7, 19], "prior": [0.01, 0.1, 0.5], "sensitivity": [0.7, 0.9, 0.99], "false_positive": [0.01, 0.05, 0.2]}`

### Exercises

1. Predict the posterior for rare events; vary the base rate while holding test characteristics fixed.

2. Reconstruct the Bernoulli MLE and Beta(2,2) MAP from the counts.

3. Verify KL = cross-entropy − entropy and reconstruct the shared-input derivative with finite differences.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Shannon, A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)

- [Baydin et al., Automatic Differentiation in Machine Learning](https://jmlr.org/papers/v18/17-468.html)

## Week 3 — Search and Bayesian networks

DFS uses a stack; minimax backs up alternating extrema; alpha-beta pruning discards branches that cannot change the root value. CSP enumerates assignments satisfying constraints. Exact Bayesian-network inference sums a factored joint distribution.

**Implementation scope:** NumPy; small graph, game tree, CSP and exact enumeration.

**Run:** `python -m futureonaut_xai.advanced reasoning`

**Parameter choices:** `{"seed": [42, 7, 19]}`

### Exercises

1. Reconstruct DFS frontier order.

2. Compare minimax leaf counts and root values with and without pruning.

3. Verify map-colouring constraints and normalisation of the Rain/Sprinkler/Wet joint distribution.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Hart et al., A*](https://doi.org/10.1109/TSSC.1968.300136)

- [Knuth and Moore, An analysis of alpha-beta pruning](https://doi.org/10.1016/0004-3702(75)90019-3)

## Week 4 — Decision Architect and Kernel Explorer

k-NN votes using distances. Trees recursively split by impurity; forests aggregate trees. SVMs maximise margins; RBF kernels express similarities in an implicit feature space.

**Implementation scope:** scikit-learn; observed fitted states, not full solver internals.

**Run:** `python -m futureonaut_xai.advanced classifiers`

**Parameter choices:** `{"seed": [42, 7, 19], "depth": [2, 3, 6], "neighbors": [1, 5, 11]}`

### Exercises

1. Compare held-out accuracy and first k-NN neighbour labels.

2. Reconstruct a tree split and compare impurity and forest votes.

3. Compare linear and RBF SVM support vectors and kernel matrices.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Random Forests](https://doi.org/10.1023/A:1010933404324)

- [Support-Vector Networks](https://doi.org/10.1007/BF00994018)

## Week 5 — Probabilistic clusters and anomaly scores

EM alternates posterior responsibilities and maximum-likelihood parameter updates. A mixture density can assign low likelihood to atypical points.

**Implementation scope:** NumPy; 1D two-component Gaussian mixture; density is not calibrated anomaly probability.

**Run:** `python -m futureonaut_xai.advanced mixture`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [5, 15, 30]}`

### Exercises

1. Check responsibilities sum to one.

2. Reconstruct weighted means and compare likelihood across iterations.

3. Compare negative log density for typical and unusual observations.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Dempster et al., Maximum Likelihood from Incomplete Data via the EM Algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)

## Week 5 — Compress Intelligence / Learn Without Labels

Autoencoders learn a nonlinear bottleneck and reconstruct inputs. Contrastive learning uses augmented positive pairs and other examples as negatives; NT-Xent normalises similarities with temperature.

**Implementation scope:** PyTorch; synthetic data, miniature AE and SimCLR-style objective.

**Run:** `python -m futureonaut_xai.advanced representations`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [15, 35, 70]}`

### Exercises

1. Inspect latent coordinates and held-out reconstructions.

2. Compare contrastive positive similarities before and after optimisation.

3. Explain augmentation assumptions, collapse and why reconstruction does not imply semantic usefulness.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Hinton and Salakhutdinov, Reducing the Dimensionality of Data with Neural Networks](https://doi.org/10.1126/science.1127647)

- [SimCLR](https://proceedings.mlr.press/v119/chen20j.html)

## Week 6 — Trust Your Confidence

Cross-validation estimates performance across folds; preprocessing must be fitted within each fold to avoid leakage. ROC-AUC measures ranking, AP summarises precision-recall, Brier and ECE describe probability reliability. Temperature is fitted on validation only.

**Implementation scope:** scikit-learn; synthetic imbalanced binary data, not epistemic uncertainty decomposition.

**Run:** `python -m futureonaut_xai.advanced reliability`

**Parameter choices:** `{"seed": [42, 7, 19]}`

### Exercises

1. Compare cross-validation scores and separate validation/test sizes.

2. Reconstruct reliability-bin ECE; compare pre/post calibration metrics.

3. Interpret paired bootstrap interval and discuss imbalance, sampling variability and leakage.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Guo et al., On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)

- [Davis and Goadrich, Relationship Between Precision-Recall and ROC Curves](https://doi.org/10.1145/1143844.1143874)

## Week 6 — Uncertainty and data leakage

Bootstrap model disagreement is a proxy for epistemic uncertainty. Conditional Bernoulli variance describes aleatoric uncertainty under the assumed model. Selecting features before cross-validation uses labels from the held-out fold.

**Implementation scope:** scikit-learn; synthetic bootstrap ensemble and intentionally invalid leakage control.

**Run:** `python -m futureonaut_xai.advanced uncertainty`

**Parameter choices:** `{"seed": [42, 7, 19]}`

### Exercises

1. Compare member variance and mean Bernoulli variance across queries.

2. Compare valid pipeline and leaked cross-validation on random labels.

3. Explain why ensemble disagreement is not a calibrated OOD score.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)

## Week 7 — Optimiser Race

SGD uses a noisy gradient estimate. Momentum accumulates velocity; Adam rescales a bias-corrected first moment by the second moment; AdamW decouples weight decay. Learning-rate scheduling changes step magnitude.

**Implementation scope:** NumPy; synthetic noisy quadratic, not a deep-model benchmark.

**Run:** `python -m futureonaut_xai.advanced optimizers`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 50, 100], "lr": [0.01, 0.05, 0.1]}`

### Exercises

1. Hold seed and learning rate fixed and compare all four trajectories.

2. Reconstruct Adam bias correction and the AdamW decay term.

3. Change learning rate and inspect the schedule and loss; explain why one landscape cannot establish universal superiority.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Adam](https://arxiv.org/abs/1412.6980)

- [AdamW](https://arxiv.org/abs/1711.05101)

## Week 7 — Regularisation and normalisation

Dropout masks activations and rescales survivors during training; batch norm and layer norm normalise different axes. Weight decay shrinks parameters. Xavier/He initialisation target different activation regimes.

**Implementation scope:** PyTorch; two bundled interventions, not isolated causal effects.

**Run:** `python -m futureonaut_xai.advanced regularization`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [15, 30, 60]}`

### Exercises

1. Reconstruct a masked activation and compare batch and layer means.

2. Compare plain and regularised networks on the same held-out split.

3. Inspect initialisation variances; explain why dropout is disabled during evaluation.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Dropout](https://jmlr.org/papers/v15/srivastava14a.html)

- [Batch Normalization](https://arxiv.org/abs/1502.03167)

- [Layer Normalization](https://arxiv.org/abs/1607.06450)

## Week 8 — Trainable CNN and Vision Transformer

CNNs learn shared spatial filters; residual connections add an identity path. ViTs embed image patches and apply self-attention. Both can be trained on the same synthetic image labels.

**Implementation scope:** PyTorch; tiny residual CNN and ViT, not full ResNet/ViT checkpoints.

**Run:** `python -m futureonaut_xai.advanced vision`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [15, 30, 60]}`

### Exercises

1. Inspect CNN kernels and feature maps.

2. Inspect ViT patch embeddings; relate patch size to token count.

3. Compare held-out accuracy without claiming performance on natural images.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [ResNet](https://arxiv.org/abs/1512.03385)

- [Vision Transformer](https://arxiv.org/abs/2010.11929)

## Week 9 — Trainable temporal architectures

RNNs compress history into a state; LSTM and GRU use gates. Causal TCNs use dilated filters and residuals. State-space recurrence uses a state transition; selective recurrence adapts it to inputs.

**Implementation scope:** PyTorch; trainable RNN/LSTM/GRU/TCN and simplified diagonal SSM, not Mamba or selective scan.

**Run:** `python -m futureonaut_xai.advanced sequence`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 40, 80]}`

### Exercises

1. Train six forecasting models on the same time-separated split.

2. Reconstruct LSTM and GRU gates; verify gate reconstruction error.

3. Compare parameter counts and held-out MSE; inspect the TCN receptive field in the core browser lab.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [LSTM](https://pubmed.ncbi.nlm.nih.gov/9377276/)

- [TCN](https://arxiv.org/abs/1803.01271)

- [Mamba](https://arxiv.org/abs/2312.00752)

## Week 10 — Train a Transformer and adapt it

Embeddings map IDs to vectors; learned QKV projections and RoPE produce masked attention. Pre-norm residual blocks include a feedforward network. Cross-entropy trains next-token prediction; KV cache reuses past keys/values. LoRA learns low-rank updates to frozen weights.

**Implementation scope:** PyTorch; integer synthetic tokens, one causal block; LoRA only output head, not pretrained LLM.

**Run:** `python -m futureonaut_xai.advanced language`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 50, 100], "heads": [1, 2, 4]}`

### Exercises

1. Inspect learned QKV, attention and residuals; verify masked future probabilities.

2. Compare cached versus full-sequence logits; inspect sampled probabilities.

3. Compare frozen-base and adapted output-head loss on a changed token rule.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

- [RoFormer](https://arxiv.org/abs/2104.09864)

- [LoRA](https://arxiv.org/abs/2106.09685)

## Week 10 — Subword tokenisation

Byte-pair encoding repeatedly merges frequent adjacent symbol pairs. Fit merge rules on training words, then reuse them on unfamiliar words.

**Implementation scope:** Character-level teaching BPE with word markers, not production byte tokenizer.

**Run:** `python -m futureonaut_xai.advanced tokenization`

**Parameter choices:** `{"seed": [42, 7, 19], "merges": [2, 6, 10]}`

### Exercises

1. Recompute the first pair count.

2. Compare held-out token segmentation across merge budgets.

3. Discuss unknown characters and byte-level vocabularies.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)

## Week 11 — Generate from Noise

VAE uses a reparameterised latent distribution and a reconstruction/KL objective. GAN optimises generator and discriminator adversarially. DDPM adds scheduled Gaussian noise and trains a noise predictor used in reverse sampling.

**Implementation scope:** PyTorch; 2D synthetic samples, beta-VAE-style loss, toy DDPM; no perceptual quality benchmark.

**Run:** `python -m futureonaut_xai.advanced generative`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 45, 90]}`

### Exercises

1. Inspect VAE latent mean, log variance, KL and reconstructions.

2. Track discriminator/generator losses; inspect generated points.

3. Step through the reverse diffusion chain and compare noise prediction losses.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)

- [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)

- [DDPM](https://arxiv.org/abs/2006.11239)

## Week 12 — Neural evidence and hypothesis graphs

A dual encoder learns query/document similarities from paired data. Retrieved evidence can ground an extractive answer. Graph paths connect facts; likelihood evidence updates explicit competing hypotheses.

**Implementation scope:** PyTorch; four fictional documents; extractive synthesis, not LLM-based RAG.

**Run:** `python -m futureonaut_xai.advanced retrieval`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 50, 100]}`

### Exercises

1. Inspect embedding similarities and retrieve a new query.

2. Check source IDs in extracted evidence and discuss lexical ambiguity.

3. Trace two-hop knowledge-graph paths and calculate posterior hypothesis weights.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906)

- [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)

## Week 12 — Retrieval-conditioned neural generation

Retrieve a document, then condition a neural next-token predictor on the retrieved document and previous token. Grounding requires verifying the generated answer against the actual source.

**Implementation scope:** Tiny neural autoregressor trained on four synthetic facts; not a pretrained RAG system.

**Run:** `python -m futureonaut_xai.advanced grounded_generation`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 60, 100]}`

### Exercises

1. Inspect retrieval ranking and source.

2. Replay generated token distributions.

3. Check whether the answer is present in the retrieved document and discuss the tiny corpus limitation.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)

## Week 13 — Deep policy learning

SARSA bootstraps the actually selected next action; DQN learns action values with replay and a target network; PPO uses a clipped probability ratio objective and a learned baseline.

**Implementation scope:** PyTorch; six-state chain; simplified PPO with Monte Carlo returns, no GAE.

**Run:** `python -m futureonaut_xai.advanced rl`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 60, 100]}`

### Exercises

1. Compare episodic returns and greedy evaluation paths.

2. Explain terminal-state targets and the DQN target-network update.

3. Compare SARSA vs PPO on-policy learning and distinguish clipped policy ratios from gradient clipping.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [DQN](https://doi.org/10.1038/nature14236)

- [PPO](https://arxiv.org/abs/1707.06347)

## Week 14 — Learn and imagine latent futures

Encode observations into a small latent state; predict next latent state using actions. Reconstruction constrains representation collapse; stop-gradient prediction resembles joint-embedding predictive learning. Planning evaluates candidate latent rollouts.

**Implementation scope:** PyTorch; deterministic reconstruction-regularised latent dynamics, not I-JEPA/Dreamer or uncertainty-aware planner.

**Run:** `python -m futureonaut_xai.advanced latent_world`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [30, 70, 120]}`

### Exercises

1. Inspect latent predictions and held-out decoded error.

2. Compare candidate rollout costs and selected action sequence.

3. Measure error after changing environmental action effectiveness; discuss model uncertainty.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [World Models](https://arxiv.org/abs/1803.10122)

- [DreamerV3](https://arxiv.org/abs/2301.04104)

- [I-JEPA](https://arxiv.org/abs/2301.08243)

## Week 14 — Uncertainty-aware model planning

Ensemble dynamics predict a distribution of rollout costs. A risk-sensitive objective adds cost dispersion to expected cost.

**Implementation scope:** Five deterministic neural models; risk heuristic, not probabilistic PETS or safety guarantee.

**Run:** `python -m futureonaut_xai.advanced uncertainty_planning`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 40, 80]}`

### Exercises

1. Compare held-out mean and ensemble spread.

2. Reconstruct each candidate mean and cost standard deviation.

3. Compare selected actions at three risk weights; discuss why ensemble spread can be miscalibrated.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](https://arxiv.org/abs/1805.12114)

## Week 15 — Explain the Decision

Permutation importance measures loss change under feature shuffle. Baseline Shapley values allocate prediction differences over coalitions; local weighted surrogates approximate nearby behaviour. Integrated gradients integrate path derivatives; Grad-CAM weights spatial maps by class gradients. Patching, ablation and counterfactuals are interventions.

**Implementation scope:** PyTorch/NumPy; exact fixed-baseline Shapley not conditional SHAP, LIME-style continuous surrogate; causal claims limited.

**Run:** `python -m futureonaut_xai.advanced explainability`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [20, 40, 80]}`

### Exercises

1. Compare permutation, exact baseline Shapley and integrated gradients; verify completeness.

2. Inspect surrogate residual and counterfactual distance; do not assume plausibility.

3. Compare activation patching and ablation; reconstruct Grad-CAM channel weights.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [SHAP](https://arxiv.org/abs/1705.07874)

- [LIME](https://arxiv.org/abs/1602.04938)

- [Integrated Gradients](https://arxiv.org/abs/1703.01365)

- [Grad-CAM](https://arxiv.org/abs/1610.02391)

## Week 15 — Challenge the Intelligence

Adversarial perturbations test local sensitivity. Group rates and equal-opportunity measures describe fairness under defined labels. Laplace noise protects a sensitivity-one count under epsilon-DP per release. Permission checks govern simulated agent calls.

**Implementation scope:** Synthetic model and agent only; no external tool execution; privacy demonstration not a private training pipeline.

**Run:** `python -m futureonaut_xai.advanced trustworthy`

**Parameter choices:** `{"seed": [42, 7, 19], "steps": [15, 30, 60]}`

### Exercises

1. Compare clean and perturbed synthetic classification accuracy.

2. Inspect group rates and discuss fairness metric conflicts.

3. Compare noisy count errors across epsilon; verify denied tools never execute.

**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.

### Research readings

- [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572)

- [Equality of Opportunity in Supervised Learning](https://arxiv.org/abs/1610.02413)

- [NIST AI RMF](https://doi.org/10.6028/NIST.AI.100-1)
