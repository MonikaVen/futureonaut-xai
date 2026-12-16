from pathlib import Path
import numpy as np
from futureonaut_xai import math, transformers, evaluation, world_models

out = Path('traces'); out.mkdir(exist_ok=True)
_, trace = math.gradient_descent(lambda x: np.sum(x*x), lambda x: 2*x, [4.], steps=30)
trace.export(out/'gradient_descent.json')
_, trace = transformers.attention(np.eye(3), np.eye(3), np.eye(3), causal=True)
trace.export(out/'attention.json')
evaluation.overfitting().export(out/'overfitting.json')
rng=np.random.default_rng(42)
s=rng.normal(size=(100,1)); a=rng.normal(size=(100,1))
model=world_models.LinearWorldModel()
model.fit(s,a,s+a).export(out/'world_model_fit.json')
action, trace=model.plan([0],[[-1],[1]],horizon=3,reward=lambda s,a:s[0])
trace.export(out/'planning.json')
print('First planned action:',action,'; exported traces to',out)
