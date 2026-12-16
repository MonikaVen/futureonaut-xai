# Futureonaut XAI v0.5.1 — Complete introductory curriculum

This version adds a 15-mission offline learning academy to v0.4. Every week has an executable teaching-scale browser laboratory, lecture notes, a worked example, three guided exercises, an evidence checklist and linked research readings. Week 7 embeds the existing v0.4 live worker-based MLP trainer. The other fourteen missions use the bundled TypeScript curriculum runtime; Python exposes the portable HTML exporter and content manifest. These new browser algorithms are not all duplicated as Python-native APIs.

```bash
python -m pip install -e .
python examples/academy.py
```

Or open `demos/Futureonaut_Academy.html` directly in a modern browser. No internet, Python server or Node.js is required to use the generated file. Reading links require internet. If a browser blocks local files, serve the demo directory with `python -m http.server 8000 --bind 127.0.0.1 --directory demos` and open `http://127.0.0.1:8000/Futureonaut_Academy.html`.

```python
from futureonaut_xai import export_academy, curriculum_manifest
export_academy('academy.html', open_browser=True)
print(curriculum_manifest()['weeks'][13]['objectives'])
```

## Teaching materials

- `curriculum/LECTURES.md` — all 15 weeks: objectives, three timed lecture blocks, worked examples, guided exercises, deliverables, discussion and papers.
- `curriculum/python_extensions.py` — runnable independent NumPy examples for the programming extensions (fresh test, convolution, recurrent derivatives, projected attention, perplexity and open-loop world models). Run `python curriculum/python_extensions.py` after installing the library.
- `curriculum/build_content.py` — author-editable content; generates the manifest and Markdown. This is a fixed curriculum dispatcher, not a universal model/manifest compiler.
- `frontend/curriculum/engine.ts` and `app.ts` — observable browser computations, parameter controls and SVG playback. Save run results and export JSON evidence; data remains local until shared. Week 7 has its own export controls.
- `validation/academy_browser.py` — Chromium smoke test. Requires Playwright and local Chromium; the automated unit suites do not require a browser.

## Scope

Teaching-scale implementations are intentional. The vision lab uses fixed convolution filters rather than trained CNNs; sequential modelling uses a scalar RNN rather than LSTM training; attention uses identity split projections rather than a full Transformer; generation uses a bigram model, retrieval is extractive TF-IDF, RL is tabular, and the world model is affine dynamics rather than a neural latent simulator. The agentic lab runs only simulated allowlisted tool decisions. These support the conceptual learning objectives without claiming production-scale AI functionality. No validated automatic grading, adaptive tutor or student account system is included.

## Development and verification

```bash
python curriculum/build_content.py
python -m unittest discover -s tests -v
npm install --prefix frontend
npm test --prefix frontend
python examples/academy.py
```

The prior v0.4 API and visualisation features remain available; the original README is preserved as `README_v04.md`.

## Week 9 extension: Temporal Convolutional Networks

Select `tcn` in Week 9 to configure kernel size, block count, dilation, convolutions per block, activation and residuals. Replay causal taps, dependency matrices, impulse responses and the future-input perturbation check. The single-channel fixed averaging kernels demonstrate the mechanism rather than train a forecasting model. RNN mode is unchanged.

```python
from futureonaut_xai.sequence import tcn
y, trace = tcn([1.0] + [0.0]*23, blocks=3, kernel_size=2, dilated=True)
print(trace.events[-1]["metrics"])
trace.export("tcn_trace.json")
```
