"""Small, directly inspectable optimisation algorithms."""
import numpy as np
from .core import Trace


def gradient_descent(objective, gradient, initial, *, learning_rate=0.1, steps=20):
    if learning_rate <= 0 or steps < 0:
        raise ValueError('Use positive learning_rate and nonnegative steps')
    x = np.asarray(initial, dtype=float).copy()
    trace = Trace('gradient_descent', dict(learning_rate=learning_rate, steps=steps))
    for i in range(steps + 1):
        loss = float(objective(x))
        g = np.asarray(gradient(x), dtype=float)
        if g.shape != x.shape:
            raise ValueError('Gradient shape must match parameter shape')
        trace.emit('optimisation_step', state=dict(parameters=x, gradient=g),
                   metrics=dict(loss=loss, gradient_norm=float(np.linalg.norm(g))),
                   equation=r'\theta_{t+1}=\theta_t-\eta\nabla L(\theta_t)',
                   explanation='Evaluate the objective and gradient at the current parameters.')
        if i < steps:
            x = x - learning_rate * g
    return x, trace
