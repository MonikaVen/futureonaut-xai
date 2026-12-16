"""Regenerate advanced recorded experiments and editable teaching notes."""
from pathlib import Path
import json
from futureonaut_xai.advanced import catalogue,run_lab
ROOT=Path(__file__).resolve().parents[1]
M=catalogue();folder=ROOT/'validation/advanced';folder.mkdir(exist_ok=True,parents=True)
for lab in M['labs']:
    t=run_lab(lab['id']);t.export(folder/(lab['id']+'.json'));print(lab['id'],len(t.events))
traces={x['id']:json.loads((folder/(x['id']+'.json')).read_text()) for x in M['labs']}
(ROOT/'futureonaut_xai/web/advanced_traces.json').write_text(json.dumps(traces,separators=(',',':'),allow_nan=False))
parts=['# Futureonaut XAI v0.6 — Advanced laboratory guide','The 15 core missions remain a 6 ECTS course. Select optional advanced labs for independent study or a follow-on semester. Every lab uses synthetic data and recorded numerical computations; there are no validated student outcome claims.','Install `pip install -e ".[advanced]"`, then run `python -m futureonaut_xai.advanced --list`. Each run exports JSON and a self-contained HTML trace viewer. In the academy advanced catalogue, change parameters to generate a matching CLI command, execute it in Python, and import the JSON. Bayes and a noiseless optimizer subset also run live in the browser.','For each exercise: write a hypothesis, run the default, change one setting, compare traces, reconstruct at least one operation, and document limitations. Use the same seed and held-out data when comparing configurations.']
for lab in M['labs']:
    parts.extend([f"## Week {lab['week']} — {lab['title']}",lab['lecture'],f"**Implementation scope:** {lab['scope']}",f"**Run:** `python -m futureonaut_xai.advanced {lab['id']}`",f"**Parameter choices:** `{json.dumps(lab['parameters'])}`",'### Exercises',*[f'{i+1}. {e}' for i,e in enumerate(lab['exercises'])],'**Deliverable:** default and intervention JSON traces, a numerical reconstruction, comparison table, and 150-word reflection.','### Research readings',*[f"- [{p['title']}]({p['url']})" for p in lab['papers']]])
(ROOT/'curriculum/ADVANCED_LABS.md').write_text('\n\n'.join(parts)+'\n')
