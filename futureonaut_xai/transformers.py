"""Single-head scaled dot-product attention without framework abstractions."""
import numpy as np
from .core import Trace


def attention(query, key, value, *, causal=False):
    q, k, v = (np.asarray(x, dtype=float) for x in (query, key, value))
    if any(x.ndim != 2 for x in (q, k, v)) or q.shape[1] != k.shape[1] or k.shape[0] != v.shape[0] or min(*q.shape, *k.shape, *v.shape) == 0:
        raise ValueError('Expected nonempty Q[n,d], K[m,d], V[m,p]')
    if causal and q.shape[0] != k.shape[0]:
        raise ValueError('Causal demo requires equal query and key sequence lengths')
    trace = Trace('scaled_dot_product_attention', dict(causal=causal))
    scores = q @ k.T / np.sqrt(q.shape[1])
    trace.emit('compatibility', state=dict(scores=scores), equation=r'S=QK^T/\sqrt{d_k}')
    mask = np.tri(*scores.shape, dtype=bool) if causal else np.ones(scores.shape, dtype=bool)
    masked = np.where(mask, scores, -np.inf)
    exp = np.exp(masked - masked.max(axis=1, keepdims=True))
    weights = exp / exp.sum(axis=1, keepdims=True)
    trace.emit('normalisation', state=dict(weights=weights, mask=mask), equation=r'A=\mathrm{softmax}(S)')
    output = weights @ v
    trace.emit('aggregation', state=dict(output=output), equation=r'O=AV',
               explanation='Attention weights describe this operation, not a complete causal explanation of model decisions.')
    return output, trace
