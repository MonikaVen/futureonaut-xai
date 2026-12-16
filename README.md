# Futureonaut XAI v0.6.0 — Core and advanced AI laboratories

Futureonaut XAI is a teaching-scale computational observability framework for AI education. The release preserves the 15 live browser missions (including the dynamic MLP builder and causal/dilated TCN) and adds **21 configurable advanced Python lab groups** with 63 guided exercises, reading links and portable observed traces. Two advanced subsets (Bayesian updating and noiseless optimiser comparison) execute live in TypeScript. The other advanced experiments are run in Python and can be replayed or imported in the offline browser catalogue; changing a Python-only parameter does not recompute the displayed default recording.

## Install and run

```bash
# Base package: NumPy, bundled browser frontend, core and advanced trace replay
python -m pip install -e .
# Full advanced computational laboratories (PyTorch, scikit-learn, matplotlib)
python -m pip install -e '.[advanced]'
python -m futureonaut_xai.advanced --list
python -m futureonaut_xai.advanced probability --config '{"prior":0.5}'
python -m futureonaut_xai.advanced sequence --config '{"steps":80,"seed":7}'
```

The CLI writes `advanced_results/<lab>.json` and `<lab>.html`; use `--out` to select the destination. Open `demos/Futureonaut_Academy.html` for the core curriculum and expand the Advanced laboratories panel, or open `demos/Futureonaut_Advanced_Labs.html` directly. Readings require internet. No network calls, downloaded model weights, datasets or account services are needed for the experiments. If local file execution is blocked, serve the demo directory with `python -m http.server 8000 --bind 127.0.0.1 --directory demos`.

```python
from futureonaut_xai import export_academy, export_advanced_academy, run_lab, advanced_catalogue
export_academy('academy.html')
export_advanced_academy('advanced.html')
trace = run_lab('language', heads=4, steps=50, seed=42)
trace.export('transformer.json')
trace.visualize('transformer.html')
print(advanced_catalogue()['labs'][0])
```

## Coverage and actual execution scope

| Week | Advanced lab IDs | Executed concepts |
|---|---|---|
| 1 | Core mission | Rules vs learned policy, shift |
| 2 | probability | Bayes, Bernoulli MLE/MAP, entropy, cross entropy, KL, scalar reverse-mode autodiff |
| 3 | reasoning | DFS, minimax/alpha-beta, CSP, exact Bayesian network |
| 4 | classifiers | k-NN, trees, forests, linear/RBF SVM |
| 5 | mixture, representations | GMM/EM, density anomaly score, AE, contrastive representations |
| 6 | reliability, uncertainty | Fold-safe CV, leakage control, imbalance, ROC-AUC/AP, Brier/ECE, validation temperature scaling, paired bootstrap, ensemble uncertainty |
| 7 | optimizers, regularization | SGD, momentum, Adam/AdamW, scheduling, dropout, batch/layer norm, initialization, decay |
| 8 | vision | Trainable small residual CNN and ViT; contrastive lab W5 |
| 9 | sequence | Trainable RNN/LSTM/GRU/TCN, diagonal SSM and input-selective recurrence; held-out forecasting, gate and kernel evidence |
| 10 | language, tokenization | BPE-style merges, learned embeddings, QKV, RoPE, residuals, FFN, pre-norm, CE, KV caching, output-head LoRA |
| 11 | generative | VAE-style objective, GAN, 16-step toy DDPM; neural next-token model W10 |
| 12 | retrieval, grounded_generation | learned dual encoder, source-linked extraction, knowledge graph, hypothesis update, retrieval-conditioned toy neural generation |
| 13 | rl | SARSA, DQN with replay/target, PPO with Monte Carlo advantage and critic |
| 14 | latent_world, uncertainty_planning | trainable encoder/dynamics/decoder, latent rollouts, action selection, shifted dynamics, ensemble risk-sensitive planning |
| 15 | explainability, trustworthy | permutation importance, fixed-baseline exact Shapley, LIME-style surrogate, IG, Grad-CAM, activation patching/ablation, counterfactual, synthetic FGSM, fairness, Laplace DP count, simulated policy gates |

## Teaching materials

- `curriculum/Handbook.pdf`: complete core handbook plus advanced lecture and lab pages.
- `curriculum/LECTURES.md`: editable 15-week core lecture content and 45 exercises.
- `curriculum/ADVANCED_LABS.md`: advanced lecture content, 63 exercises, configuration choices, scope and research links.
- `futureonaut_xai/web/advanced_manifest.json`: authoritative advanced catalogue. Modify this JSON to edit lesson text and permissible configuration choices; new algorithms still require a registry entry and implementation. This is not a universal model/manifest compiler.
- `curriculum/build_advanced.py`: regenerate default numerical traces, portable trace bundle and Markdown notes (advanced dependencies required). Runtime-generated recordings are provenance-labelled, not scripted success messages.
- `validation/advanced/`: actual executed default trace JSON files; `validation/advanced_runs.txt` enumerates events.

## Scientific limitations

These are deliberately small synthetic experiments, not production benchmarks. PyTorch/scikit-learn wrap existing numerical engines, and the traces expose selected states, not all internal solver operations. The state-space experiment demonstrates simplified diagonal/conditional recurrence, **not full Mamba**; the latent learner is reconstruction-regularised predictive learning, **not a complete JEPA/Dreamer implementation**. LoRA adapts only the tiny Transformer's output head. The retrieval-conditioned generator uses four synthetic documents; it is not a pretrained or externally grounded LLM. Fixed-baseline Shapley does not estimate conditional SHAP values, and the LIME-style local surrogate is not the reference LIME package. The PPO example uses Monte Carlo returns without GAE; results are not a performance ranking. Ensemble spread is not calibrated uncertainty, and risk-sensitive planning is not a safety guarantee. The privacy example simulates individual sensitivity-one count releases; repeated releases require composition accounting. The agent operates only simulated allowlisted tools. No independent student study, validated grading, universal runtime, production privacy or safety guarantee is provided.

Core course remains 6 ECTS, with the advanced material intended for elective independent work or a second semester. The original APIs remain available (see `README_v051.md`, `README_v04.md`).

## Build and verification

```bash
python -m pip install -e '.[advanced]'
python curriculum/build_content.py
python curriculum/build_advanced.py
npm install --prefix frontend
npm test --prefix frontend
python -m unittest discover -s tests -v
python curriculum/build_handbook.py
python examples/academy.py
python examples/advanced.py
```

`validation/advanced_browser.py` requires Playwright and `/usr/bin/chromium`. Adjust the executable for your platform. On this release, 44 Python tests and 39 TypeScript tests passed; the advanced browser smoke test verified all 21 default recordings, both live subsets, JSON import and embedded navigation. Advanced tests skip if PyTorch or scikit-learn is missing; install the extra for full verification. Full browser regression logs are in `validation/`. Results depend on seeds, dependency versions, dtype and platform; no bitwise portability claim is made.
