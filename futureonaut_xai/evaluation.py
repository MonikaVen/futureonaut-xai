"""Controlled educational experiment: polynomial complexity vs generalisation."""
import numpy as np
from .core import Trace


def overfitting(*, degrees=(1, 3, 5, 9, 15), seed=42, train_size=20, validation_size=120, noise=0.25):
    degrees = tuple(degrees)
    if train_size < 2 or validation_size < 1 or noise < 0 or not degrees or any(d < 0 or d >= train_size for d in degrees):
        raise ValueError('Require 0 <= degree < train_size, positive sample counts, nonnegative noise')
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, train_size)
    y = np.sin(np.pi*x) + rng.normal(0, noise, train_size)
    xv = rng.uniform(-1, 1, validation_size)
    yv = np.sin(np.pi*xv) + rng.normal(0, noise, validation_size)
    trace = Trace('polynomial_generalisation', dict(seed=seed, degrees=degrees, train_size=train_size, validation_size=validation_size, noise=noise))
    grid = np.linspace(-1, 1, 200)
    for d in degrees:
        model = np.polynomial.Polynomial.fit(x, y, d, domain=[-1, 1])
        train = float(np.mean((model(x)-y)**2))
        val = float(np.mean((model(xv)-yv)**2))
        trace.emit('fit_and_evaluate', state=dict(degree=d, x=x, y=y, validation_x=xv, validation_y=yv, grid=grid, prediction=model(grid)),
                   metrics=dict(train_mse=train, validation_mse=val, gap=val-train),
                   explanation='Fit on training examples only; evaluate on independent validation examples.')
    return trace
