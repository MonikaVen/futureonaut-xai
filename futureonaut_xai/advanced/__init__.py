"""Advanced lab registry. Optional dependencies are imported only for selected labs."""
from importlib import import_module
from inspect import signature
from pathlib import Path
import json
from importlib.resources import files

LABS={
 'uncertainty':('classical','uncertainty'), 'tokenization':('neural_labs','tokenization'), 'uncertainty_planning':('intelligence','uncertainty_planning'), 'grounded_generation':('intelligence','grounded_generation'),
 'probability':('math_search','probability'), 'optimizers':('math_search','optimizers'), 'reasoning':('math_search','reasoning'),
 'classifiers':('classical','classification'), 'mixture':('classical','mixture'), 'reliability':('classical','reliability'),
 'representations':('neural_labs','representation'), 'regularization':('neural_labs','regularization'), 'vision':('neural_labs','vision'), 'sequence':('neural_labs','sequence_models'), 'language':('neural_labs','language'), 'generative':('neural_labs','generative'),
 'explainability':('intelligence','explainability'), 'trustworthy':('intelligence','trustworthy'), 'retrieval':('intelligence','retrieval'), 'rl':('intelligence','rl'), 'latent_world':('intelligence','latent_world'),
}

def catalogue():
    return json.loads(files('futureonaut_xai').joinpath('web','advanced_manifest.json').read_text(encoding='utf-8'))

def run_lab(name, **config):
    """Run one bounded teaching experiment and return a versioned Trace."""
    if name not in LABS: raise KeyError(f'Unknown lab {name}; select from {list(LABS)}')
    # Manifest sets supported overrides; bound computation and reject unknown keys.
    lab=next(x for x in catalogue()['labs'] if x['id']==name)
    options=lab['parameters']; unknown=set(config)-set(options)
    if unknown: raise ValueError(f'Unsupported parameters: {sorted(unknown)}')
    for key,value in config.items():
        if isinstance(value,bool) or value not in options[key]: raise ValueError(f'{key} must be one of {options[key]}')
    module,fn=LABS[name]; f=getattr(import_module(f'.{module}',__name__),fn)
    return f(**config)

def export_lab(name,path='advanced_lab.html',**config):
    return run_lab(name,**config).visualize(path)

def export_advanced_academy(path='advanced_academy.html', *, open_browser=False):
    """Export offline advanced lessons and default Python traces, plus live maths subsets."""
    import re,webbrowser
    assets=files('futureonaut_xai').joinpath('web')
    data={'manifest':catalogue(),'traces':json.loads(assets.joinpath('advanced_traces.json').read_text())}
    replacements={'__ADVANCED_DATA__':json.dumps(data,ensure_ascii=True,allow_nan=False).replace('<','\\u003c'),'__ADVANCED_JS__':assets.joinpath('advanced.js').read_text()}
    out=Path(path).resolve();out.write_text(re.sub('|'.join(replacements),lambda m:replacements[m.group()],assets.joinpath('advanced.html').read_text()),encoding='utf-8')
    if open_browser:webbrowser.open(out.as_uri())
    return out
