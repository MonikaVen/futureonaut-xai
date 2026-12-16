"""Versioned, JSON-compatible observations of executed algorithms."""
from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('Non-finite trace value; check input and numerical stability')
    return value

@dataclass
class Trace:
    algorithm: str
    config: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    schema_version: str = '1.0'

    def emit(self, kind, *, state=None, metrics=None, equation=None, explanation=None):
        event = _jsonable(dict(step=len(self.events), kind=kind, state=state or {},
                               metrics=metrics or {}, equation=equation,
                               explanation=explanation, provenance='observed_computation'))
        self.events.append(event)
        return event

    def series(self, metric):
        return [(e['step'], e['metrics'][metric]) for e in self.events if metric in e['metrics']]

    def to_dict(self):
        return _jsonable(dict(schema_version=self.schema_version, algorithm=self.algorithm,
                              config=self.config, events=self.events))

    def export(self, path):
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False), encoding='utf-8')
        return path

    def plot(self, *metrics):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        for metric in metrics:
            pairs = self.series(metric)
            if not pairs:
                raise KeyError(metric)
            x, y = zip(*pairs)
            ax.plot(x, y, label=metric)
        ax.set(xlabel='Trace step', title=self.algorithm)
        ax.legend()
        return fig, ax

    def visualize(self, path='futureonaut.html', *, open_browser=False):
        """Export an animated, self-contained browser viewer of this trace."""
        from .visualisation import export_html
        return export_html(self, path, open_browser=open_browser)

    visualise = visualize
