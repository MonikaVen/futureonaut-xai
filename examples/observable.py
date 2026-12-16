"""Generate real computation traces and a self-contained browser explorer."""
from pathlib import Path
import json
import numpy as np
from futureonaut_xai.neural import MLP
from futureonaut_xai.optim import clip_gradients

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'traces'; out.mkdir(exist_ok=True)
x=np.array([[0,0],[0,1],[1,0],[1,1]],float); y=np.array([0,1,1,0])
model=MLP([2,4,1],seed=42)
initial=[model.trace_forward(a).to_dict() for a in x]
training=model.fit(x,y,epochs=1200,learning_rate=.7,max_norm=1.,trace_every=100)
training.export(out/'xor_training.json')
predictions=[model.trace_forward(a).to_dict() for a in x]
for i,a in enumerate(x): model.trace_forward(a).export(out/f'xor_prediction_{i}.json')
# A deliberately active clipping step, independent of the XOR training run.
step_model=MLP([2,3,1],seed=42)
step=step_model.train_step([[2.,3.]],[1.],learning_rate=.2,max_norm=.01)
step.export(out/'clipped_training_step.json')
clipping=[]
for mode in ['norm','value']:
    for threshold in [1,2,3,4,5,6,8,10,13,15]:
        _,t=clip_gradients({'weights':[3.,4.],'bias':[12.]},threshold,mode=mode)
        clipping.append(t.to_dict())
_,t=clip_gradients({'weights':[3.,4.],'bias':[12.]},5.)
t.export(out/'gradient_clipping.json')
data={'initial':initial,'trained':predictions,'targets':y.tolist(),'clipping':clipping,
      'step':step.to_dict(),'history':[e['metrics'] for e in training.events]}
summary={'initial_loss':training.events[0]['metrics']['loss_before'],'final_loss':training.events[-1]['metrics']['loss_after'],
         'predictions':model.predict(x).ravel().tolist(),'accuracy':float(np.mean((model.predict(x).ravel()>=.5)==y)),
         'clipped_step':next(e['metrics'] for e in step.events if e['kind']=='gradient_clipping')}
(out/'observable_summary.json').write_text(json.dumps(summary,indent=2))
html=(ROOT/'examples'/'explorer_template.html').read_text().replace('__TRACE_DATA__',json.dumps(data,allow_nan=False).replace('</','<\\/'))
(ROOT/'demos'/'Observable_AI_Explorer.html').write_text(html,encoding='utf-8')
print(json.dumps(summary,indent=2))
