"""Generate a multi-experiment offline TypeScript viewer from real traces."""
from pathlib import Path
import json
from futureonaut_xai import Trace, export_html

ROOT = Path(__file__).resolve().parents[1]
traces = {}
for name, filename in {
    'XOR prediction (trained)': 'xor_prediction_1.json',
    'Neural training step': 'clipped_training_step.json',
    'Gradient clipping': 'gradient_clipping.json',
    'XOR learning curve': 'xor_training.json',
    'Gradient descent': 'gradient_descent.json',
    'Generalisation': 'overfitting.json',
    'Transformer attention': 'attention.json',
    'World model planning': 'planning.json',
}.items():
    d = json.loads((ROOT/'traces'/filename).read_text())
    traces[name] = Trace(**d)
print(export_html(traces, ROOT/'demos'/'TypeScript_Explorer.html'))
