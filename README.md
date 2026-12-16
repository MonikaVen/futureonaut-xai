# Repository status

The v0.4 standalone browser demo is available in `demos/Dynamic_Model_Builder.html`. The full Python/TypeScript source distribution has not yet been transferred to this repository. The following documentation describes the tested local v0.4 distribution; source-install commands require that distribution.

# Futureonaut XAI 0.4.0 — Dynamic model builder and browser training

A NumPy educational AI library with a bundled, offline TypeScript visualisation engine. No Node.js or web server is required for end users. This release extends the tested local v0.3 source snapshot, not a clone of the remote GitHub repository.

## New in v0.4: interactive learning laboratory

```python
from futureonaut_xai import export_learning_lab

export_learning_lab('teach_the_machine.html', open_browser=True,
                    defaults={'depth': 2, 'dataset': 'xor', 'seed': 42})
```

Open `demos/Dynamic_Model_Builder.html` for a ready-to-run version. No server, CDN, Node.js or Python runtime is needed to use the generated HTML. The frontend performs full-batch mean-squared-error SGD in TypeScript with a sigmoid output. Its editable architecture has two inputs, zero to three hidden layers (independent widths from 1–8 and activation functions), and one output. Configure XOR, AND, OR or XNOR, seed, learning rate, gradient clipping mode/threshold, and target epoch (maximum 10,000). Build/reset applies the selected configuration and reinitialises the network. Train one step, 100 steps or to a target; pause retains the last completed chunk. Training uses a blob Web Worker with batches of at most 25 updates and falls back to bounded main-thread batches if worker construction is unavailable. The displayed metrics and decision surface are refreshed at chunk boundaries.

Select a sample or custom input, animate the forward pass, and inspect neuron calculations. The last training trace includes activation derivatives, error signals, raw and clipped gradients, and before/after weights and biases. Save runs and export JSON evidence including model snapshots, loss histories, the last detailed training trace, a matched clipping experiment, hypotheses and reflections. Saved runs live in browser memory until exported. The XOR comparison requires the same seed, dataset, learning rate, clipping settings and 1,000 epochs; different architectures have different initial parameter arrays. Clipping comparisons instead use identical arrays. These are formative checks, not validated grading or educational outcome measures. Decision surfaces interpolate Boolean training inputs and do not establish generalisation.

### Development and verification

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
npm install --prefix frontend
npm test --prefix frontend
python examples/learning_lab.py
```

`frontend/learning/` contains the TypeScript trainer, worker, interface, manifest and build script. `futureonaut_xai/web/` contains compiled assets. The new builder is a separate interface from the v0.3 trace viewer, and both are bundled in the Python package. The mission manifest configures the supplied lesson, not arbitrary new games. No server-side training, persistent accounts, arbitrary datasets, or full drag-and-drop architecture graph are included.

## Quick start

```bash
python -m pip install -e .
python examples/visualise.py
```

Open `demos/TypeScript_Explorer.html` in a browser. The explorer includes eight real Python trace experiments, playback, stepping, speed control, keyboard-selectable neurons, live forward prediction from exported weights, gradient clipping threshold/mode interventions, attention matrices, training curves and world-model rollout replay. Raw evidence and equations are available for inspection. Live browser recomputations are explicitly labelled separately from recorded Python computations.

## Use the visualisation engine from Python

```python
from futureonaut_xai.neural import MLP
from futureonaut_xai.optim import clip_gradients
from futureonaut_xai import export_html

model = MLP([2, 4, 1], seed=42)
model.fit([[0,0], [0,1], [1,0], [1,1]], [0,1,1,0],
          epochs=1200, learning_rate=.7, max_norm=1., trace_every=100)
trace = model.trace_forward([0,1])
trace.visualize('prediction.html', open_browser=True)
# British spelling is also supported: trace.visualise(...)
_, clipping = clip_gradients({'w':[3.,4.], 'b':[12.]}, 5.)
export_html({'Prediction': trace, 'Clipping': clipping}, 'laboratory.html')
```

HTML files embed the compiled JS, CSS and traces. Share only if the underlying model parameters and inputs may be disclosed. JSON import is intended for trusted small educational traces (20 MB import limit; schema envelope checks, not full adversarial-input validation).

## Develop the frontend

```bash
npm install --prefix frontend
npm run build --prefix frontend
npm test --prefix frontend
python -m unittest discover -s tests -v
python examples/visualise.py
```

`frontend/src/engine.ts` implements pure forward and clipping operations, `frontend/src/viewer.ts` implements the SVG and playback interface. TypeScript 5.8.3 is pinned. Compiled JS is stored in `futureonaut_xai/web/` and included in Python distributions via package data. GitHub Actions CI is provided (not run remotely yet). The offline viewer supports small MLPs (up to 16 neurons per layer and 10 layers); more extensive tensors remain inspectable as raw trace data. Live browser training, arbitrary network editing and hosted collaboration are not implemented. Backpropagation and training are replayed from Python, not performed in the browser. The browser has no Python dependency at runtime.

## Previous version documentation

### v0.2 computational API and legacy explorer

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
