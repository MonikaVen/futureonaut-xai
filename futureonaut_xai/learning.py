"""Export the bundled offline browser model builder and training laboratory."""
from importlib.resources import files
from pathlib import Path
import json
import re
import webbrowser


def export_learning_lab(path='learning_lab.html', *, open_browser=False, defaults=None):
    """Export a self-contained HTML lab. Optional defaults select manifest values.

    Training is performed in the browser, not in Python. All model data and
    student evidence remain local unless the student exports and shares them.
    """
    assets = files('futureonaut_xai').joinpath('web')
    manifest = json.loads(assets.joinpath('learning_manifest.json').read_text(encoding='utf-8'))
    for key, value in (defaults or {}).items():
        if key not in manifest['parameters'] or value not in manifest['parameters'][key]['values']:
            raise ValueError(f'Unsupported default: {key}={value!r}')
        manifest['parameters'][key]['default'] = value
    substitutions = {'__MANIFEST__': json.dumps(manifest, allow_nan=False).replace('<', '\\u003c'),
                     '__JS__': assets.joinpath('learning.js').read_text(encoding='utf-8'),
                     '__WORKER__': assets.joinpath('learning_worker.js').read_text(encoding='utf-8')}
    html = re.sub(r'__MANIFEST__|__JS__|__WORKER__', lambda m: substitutions[m.group()], assets.joinpath('learning.html').read_text(encoding='utf-8'))
    out = Path(path).resolve()
    out.write_text(html, encoding='utf-8')
    if open_browser:
        webbrowser.open(out.as_uri())
    return out
