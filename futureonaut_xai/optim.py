"""Observable gradient clipping, independent of any model backend."""
import numpy as np
from .core import Trace


def clip_gradients(gradients, max_norm=1.0, *, mode='norm'):
    """Clip a dict of named gradient tensors without mutating the inputs.

    norm: one global L2 norm over all tensors; value: elementwise bound.
    Returns a dict of clipped tensors and a JSON-compatible computation trace.
    """
    if mode not in ('norm', 'value') or not np.isfinite(max_norm) or max_norm <= 0:
        raise ValueError('Use mode norm/value and a finite positive max_norm')
    if not isinstance(gradients, dict) or not gradients:
        raise ValueError('Supply a nonempty dict of named gradient tensors')
    raw = {k: np.asarray(v, dtype=float).copy() for k,v in gradients.items()}
    if not all(isinstance(k,str) and v.size and np.isfinite(v).all() for k,v in raw.items()):
        raise ValueError('Gradient tensors must be nonempty and finite; names must be strings')
    flat = np.concatenate([v.ravel() for v in raw.values()])
    # Scale before squaring to avoid avoidable overflow.
    peak = np.max(np.abs(flat))
    norm = float(peak * np.linalg.norm(flat/peak)) if peak else 0.0
    if not np.isfinite(norm):
        raise ValueError('Gradient norm exceeds floating point range')
    scale = min(1., max_norm/norm) if norm else 1.
    out = {k: v*scale if mode=='norm' else np.clip(v,-max_norm,max_norm) for k,v in raw.items()}
    after = np.concatenate([v.ravel() for v in out.values()])
    peak_after = np.max(np.abs(after))
    after_norm = float(peak_after*np.linalg.norm(after/peak_after)) if peak_after else 0.
    t = Trace('gradient_clipping', {'mode':mode,'threshold':float(max_norm)})
    t.emit('gradient_clipping', state={'raw_gradients':raw,'clipped_gradients':out,
          'scale':scale if mode=='norm' else None,'threshold':float(max_norm), 'mode':mode},
          metrics={'norm_before':norm,'norm_after':after_norm,
                   'clipped_components':int(sum(np.count_nonzero(raw[k]!=out[k]) for k in raw))},
          equation=r'g\prime=g\min(1,c/\|g\|_2)' if mode=='norm' else r'g\prime_i=\min(c,\max(-c,g_i))',
          explanation='Global norm clipping preserves direction; value clipping bounds each component independently.' if mode=='norm' else 'Each component is bounded independently; direction may change.')
    return out,t
