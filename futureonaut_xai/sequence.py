"""Inspectable, single-channel causal temporal convolution stacks."""
import numpy as np
from .core import Trace


def temporal_convolution(inputs, kernel=(0.5, 0.5), *, dilation=1):
    """Length-preserving causal cross-correlation, kernel ordered current to past."""
    x, w = np.asarray(inputs, dtype=float), np.asarray(kernel, dtype=float)
    if x.ndim != 1 or w.ndim != 1 or not x.size or not w.size or not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError('Expected finite nonempty one-dimensional input and kernel')
    if not isinstance(dilation, (int, np.integer)) or dilation < 1:
        raise ValueError('dilation must be a positive integer')
    return np.array([sum(w[j]*x[t-j*dilation] for j in range(len(w)) if t-j*dilation>=0) for t in range(len(x))])


def tcn(inputs, *, kernel_size=2, blocks=3, dilated=True, convolutions_per_block=1, activation='linear', residual=False):
    """Fixed averaging kernels; inspect causal taps, residuals and receptive field.

    This is a pedagogical TCN, not a learned multi-channel architecture.
    """
    x = np.asarray(inputs, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('Expected a finite nonempty one-dimensional sequence')
    if not all(isinstance(v, (int,np.integer)) and v>=1 for v in (kernel_size,blocks,convolutions_per_block)) or blocks>8 or kernel_size>16 or convolutions_per_block>2:
        raise ValueError('Use kernel_size 1–16, blocks 1–8 and one or two convolutions per block')
    funcs={'linear':lambda z:z,'relu':lambda z:np.maximum(z,0),'tanh':np.tanh}
    if activation not in funcs: raise ValueError('Unknown activation')
    config=dict(kernel_size=kernel_size,blocks=blocks,dilated=dilated,convolutions_per_block=convolutions_per_block,activation=activation,residual=residual)
    trace=Trace('temporal_convolutional_network',config)
    a=x.copy(); rf=1; offsets={0}; kernel=np.full(kernel_size,1/kernel_size)
    for b in range(blocks):
        d=2**b if dilated else 1; skip=a.copy()
        for c in range(convolutions_per_block):
            previous=a.copy(); z=temporal_convolution(previous,kernel,dilation=d); a=funcs[activation](z)
            rf+=(kernel_size-1)*d; offsets={v+j*d for v in offsets for j in range(kernel_size)}
            trace.emit('tcn_convolution',state=dict(block=b+1,convolution=c+1,dilation=d,kernel=kernel,input=previous,preactivation=z,output=a,tap_indices=[[t-j*d for j in range(kernel_size)] for t in range(len(x))]),metrics={'receptive_field':rf},equation='z[t] = sum_j w[j] x[t-j*d]',explanation='Negative tap indices are left zero padding.')
        if residual:
            a=a+skip
            trace.emit('tcn_residual',state={'skip':skip,'output':a},metrics={'receptive_field':rf},equation='output = convolution_stack + skip',explanation='Identity residual; no change to maximum receptive-field span.')
    trace.emit('tcn_summary',state={'input':x,'output':a,'reachable_offsets':sorted(offsets)},metrics={'receptive_field':rf,'reachable_offsets':len(offsets)},explanation='Structural receptive field, not a guarantee of effective learned memory.')
    return a,trace
