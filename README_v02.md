# Futureonaut XAI 0.2.0 — Observable neural computation

An educational NumPy library for Futureonaut Academy. This source release extends v0.1 with observable multilayer perceptrons, analytic backpropagation, gradient clipping and an offline prediction explorer. It is not published to PyPI.

## Start here

Open `demos/Observable_AI_Explorer.html` in a browser. No installation, network requests or server needed. The explorer replays actual Python-generated traces for four XOR inputs, before and after training, and separate clipping/training-step examples. It does not retrain the network in JavaScript.

Python 3.10+ and NumPy:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/run.py
python examples/observable.py
```

Optional plotting: `python -m pip install -e '.[plot]'`.

## Observe a prediction

```python
from futureonaut_xai.neural import MLP
m = MLP([2, 4, 1], activation='tanh', output_activation='sigmoid', seed=42)
X = [[0,0],[0,1],[1,0],[1,1]]
y = [0,1,1,0]
fit = m.fit(X, y, epochs=1200, learning_rate=.7, max_norm=1., trace_every=100)
print(m.predict(X))
trace = m.trace_forward([0,1])
for event in trace.events:
    print(event['kind'], event['state'])
trace.export('prediction.json')
```

The `forward_layer` event records every input activation, weight, individual product, bias, preactivation and output. Weights are indexed `[output_neuron, input_neuron]`. Supported activations: linear, ReLU, tanh, sigmoid. `predict` returns a two-dimensional array `[samples, outputs]`. The teaching loss is mean squared error over all samples and output units. A single sigmoid output can be thresholded for binary classification, but is not assumed calibrated.

## Observe backpropagation and clipping

```python
from futureonaut_xai.optim import clip_gradients
clipped, trace = clip_gradients({'weights':[3.,4.], 'bias':[12.]}, 5.)
print(trace.events[0]['metrics'])
step = m.train_step([[0,1]], [1], learning_rate=.1, max_norm=.01)
step.export('training_step.json')
```

`mode='norm'` clips the joint L2 norm over ALL weights and biases with a single scale; `mode='value'` clamps individual components. The threshold is named `max_norm` for both modes for API consistency. Value clipping does not bound the global norm to that threshold. Raw arrays are not mutated. In the network, clipping occurs after backpropagation and before SGD. Each training-step trace records batch forward pass, MSE, layerwise upstream gradients, activation derivatives, deltas, weight and bias gradients, raw/applied gradients, parameters before/after, and post-update predictions. Use `max_norm=None` to disable clipping. `fit` records metrics every epoch and full detail every `trace_every` epochs (and the final epoch); it is deliberately intended for small educational workloads, not large-scale training.

## Learning exercises

- M02: Calculate the global norm of [3,4,12]. Predict the scale at thresholds 5 and 15; compare with value clipping. Explain why componentwise clipping can alter direction.
- M07: Select an XOR sample and a hidden neuron. Reconstruct the weighted sum from the trace, apply tanh, then compute the sigmoid output. Compare the initial and trained model.
- M07: Reconstruct an SGD update from the raw and clipped gradients. Verify the actual parameter values. Compare `max_norm=None` and several thresholds on the same initialisation; assess loss, update size and stability, not just speed.
- M06: Explain why fitting all four XOR inputs is not evidence of out-of-distribution generalisation.

## Retained v0.1 modules

- `math.gradient_descent`: objective, parameter and gradient at each iteration.
- `evaluation.overfitting`: polynomial regression on noisy synthetic sine data with independent validation data, no held-out test set.
- `transformers.attention`: single-head scaled dot-product attention, optional causal mask. Attention is not inherently causal attribution.
- `world_models.LinearWorldModel`: least-squares action-conditioned dynamics and bounded exhaustive planning, not a neural latent model.
- `core.Trace`: versioned JSON events and optional metric plots. New events use the existing schema, preserving compatibility.

## Validation and limitations

15 tests cover legacy functions, clipping, zero/invalid inputs, numerical finite-difference gradient checks across activations, forward replay, parameter-update replay, immutable trace snapshots and XOR convergence. See `traces/observable_summary.json` for the generated numerical results. The offline explorer uses fixed trained/untrained checkpoints and precomputed clipping thresholds. It is not an arbitrary architecture editor or live browser training engine. This release adds transparent computation, not a general causal explanation method for black-box predictions. PyTorch adapters, larger models, adaptive tutoring and curriculum-wide assessment remain proposed. Full traces can be large and contain sensitive inputs; use small synthetic examples and avoid sharing private data.
