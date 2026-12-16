"""Offline, self-contained interactive visualisations of schema 1.0 traces."""
from importlib.resources import files
from pathlib import Path
import json
import re
import webbrowser
from .core import Trace


def export_html(traces, path='futureonaut.html', *, open_browser=False):
    """Export one Trace or a mapping of display names to Trace objects.

    Compiled TypeScript, CSS and trace data are embedded; no CDN/server needed.
    Only share exported HTML when its embedded computation data is safe to disclose.
    """
    if isinstance(traces, Trace):
        traces = {traces.algorithm: traces}
    if not isinstance(traces, dict) or not traces or not all(isinstance(k, str) and isinstance(v, Trace) and v.events for k,v in traces.items()):
        raise ValueError('Provide a nonempty Trace or dict of named nonempty Trace objects')
    assets = files('futureonaut_xai').joinpath('web')
    data = json.dumps({k:v.to_dict() for k,v in traces.items()}, ensure_ascii=True, allow_nan=False).replace('<', '\\u003c')
    replacements = {'__CSS__': assets.joinpath('viewer.css').read_text(encoding='utf-8'), '__JS__': assets.joinpath('viewer.js').read_text(encoding='utf-8'), '__DATA__': data}
    html = re.sub(r'__CSS__|__JS__|__DATA__', lambda m: replacements[m.group()], assets.joinpath('viewer.html').read_text(encoding='utf-8'))
    path = Path(path).resolve()
    path.write_text(html, encoding='utf-8')
    if open_browser:
        webbrowser.open(path.as_uri())
    return path
