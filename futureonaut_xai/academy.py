"""Self-contained curriculum renderer with a bundled TypeScript runtime."""
from importlib.resources import files
from pathlib import Path
import json
import re
import webbrowser
from tempfile import TemporaryDirectory
from .learning import export_learning_lab
from .advanced import export_advanced_academy


def curriculum_manifest():
    """Return a fresh copy of the bundled 15-week lecture/lab specification."""
    return json.loads(files('futureonaut_xai').joinpath('web', 'academy_manifest.json').read_text(encoding='utf-8'))


def export_academy(path='futureonaut_academy.html', *, open_browser=False):
    """Export offline lessons, live computations and the original model builder."""
    assets = files('futureonaut_xai').joinpath('web')
    with TemporaryDirectory() as temp:
        builder = export_learning_lab(Path(temp) / 'builder.html').read_text(encoding='utf-8')
        advanced = export_advanced_academy(Path(temp) / 'advanced.html').read_text(encoding='utf-8')
    def safe_json(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    values = {'__ACADEMY_MANIFEST__': safe_json(curriculum_manifest()), '__BUILDER_HTML__': safe_json(builder), '__ADVANCED_HTML__': safe_json(advanced), '__ACADEMY_JS__': assets.joinpath('academy.js').read_text(encoding='utf-8')}
    template = assets.joinpath('academy.html').read_text(encoding='utf-8')
    out = Path(path).resolve()
    out.write_text(re.sub('|'.join(values), lambda m: values[m.group()], template), encoding='utf-8')
    if open_browser:
        webbrowser.open(out.as_uri())
    return out
