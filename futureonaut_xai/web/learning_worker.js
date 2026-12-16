"use strict";
/** Pure trace operations. JS forward results are separately labelled from Python observations. */
var FX;
(function (FX) {
    function activate(z, name) { switch (name) {
        case 'linear': return z;
        case 'relu': return Math.max(0, z);
        case 'tanh': return Math.tanh(z);
        case 'sigmoid': return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
        default: throw Error('Unsupported activation ' + name);
    } }
    FX.activate = activate;
    function forward(t, input) {
        const layers = t.events.filter(e => e.kind === 'forward_layer');
        if (!layers.length || input.length !== layers[0].state.inputs.length || !input.every(Number.isFinite))
            throw Error('Invalid network or inputs');
        let a = input.slice();
        const events = [];
        const emit = (kind, state) => events.push({ step: events.length, kind, state, metrics: {}, provenance: 'browser_recomputed' });
        emit('input', { input: a });
        for (const e of layers) {
            const s = e.state;
            const contributions = s.weights.map((row) => row.map((w, i) => w * a[i]));
            const z = contributions.map((r, j) => r.reduce((p, v) => p + v, 0) + s.biases[j]);
            const next = z.map(v => activate(v, s.activation));
            if (!z.every(Number.isFinite) || !next.every(Number.isFinite))
                throw Error('Non-finite prediction');
            emit('forward_layer', { ...s, inputs: a, contributions, weighted_sum: z, outputs: next });
            a = next;
        }
        const state = { prediction: a };
        if (a.length === 1 && layers[layers.length - 1]?.state.activation === 'sigmoid')
            state.predicted_class = Number(a[0] >= (t.config.threshold ?? .5));
        emit('prediction', state);
        return { ...t, events };
    }
    FX.forward = forward;
    function clip(g, threshold, mode) {
        if (!g.length || !g.every(Number.isFinite) || !Number.isFinite(threshold) || threshold <= 0)
            throw Error('Invalid clipping inputs');
        const before = Math.hypot(...g);
        if (!Number.isFinite(before))
            throw Error('Non-finite norm');
        const scale = before ? Math.min(1, threshold / before) : 1;
        const clipped = g.map(v => mode === 'norm' ? v * scale : Math.max(-threshold, Math.min(threshold, v)));
        return { raw: g, clipped, before, after: Math.hypot(...clipped), scale: mode === 'norm' ? scale : null };
    }
    FX.clip = clip;
    function validate(value) { const t = value; if (!t || t.schema_version !== '1.0' || typeof t.algorithm !== 'string' || !t.config || !Array.isArray(t.events) || !t.events.length || !t.events.every((e, i) => e && e.step === i && typeof e.kind === 'string' && e.state && e.metrics))
        throw Error('Expected nonempty schema 1.0 computation trace'); return t; }
    FX.validate = validate;
})(FX || (FX = {}));
/// <reference path="../src/engine.ts" />
var Learn;
(function (Learn) {
    Learn.X = [[0, 0], [0, 1], [1, 0], [1, 1]], Learn.Y = [0, 1, 1, 0];
    Learn.targets = (c) => ({ xor: Learn.Y, and: [0, 0, 0, 1], or: [0, 1, 1, 1], xnor: [1, 0, 0, 1] })[c.dataset ?? 'xor'];
    const acts = ['linear', 'tanh', 'relu', 'sigmoid'];
    function init(c) {
        if (c.layers.length < 2 || c.layers.length > 5 || c.layers[0] !== 2 || c.layers[c.layers.length - 1] !== 1 || c.layers.some(n => !Number.isInteger(n) || n < 1 || n > 8) || !Number.isInteger(c.seed) || c.seed < 0 || c.seed > 4294967295 || !Number.isFinite(c.learning_rate) || c.learning_rate <= 0 || c.learning_rate > 5 || !acts.includes(c.activation) || c.activations && (c.activations.length !== c.layers.length - 2 || c.activations.some(a => !acts.includes(a))) || c.clip !== null && (!Number.isFinite(c.clip) || c.clip <= 0) || c.clip_mode && !['norm', 'value'].includes(c.clip_mode) || !Learn.targets(c))
            throw Error('Invalid bounded experiment configuration');
        let s = c.seed >>> 0;
        const u = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return (s + .5) / 4294967296; };
        const normal = () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
        return { config: structuredClone(c), weights: c.layers.slice(1).map((n, l) => Array.from({ length: n }, () => Array.from({ length: c.layers[l] }, () => normal() * Math.sqrt(2 / (n + c.layers[l]))))), biases: c.layers.slice(1).map(n => Array(n).fill(0)), epoch: 0 };
    }
    Learn.init = init;
    function prediction(m, x) {
        const t = { schema_version: '1.0', algorithm: 'mlp_prediction', config: { ...m.config, threshold: .5 }, events: m.weights.map((weights, l) => ({ step: l, kind: 'forward_layer', state: { layer: l + 1, weights, biases: m.biases[l], inputs: Array(m.config.layers[l]).fill(0), activation: l === m.weights.length - 1 ? 'sigmoid' : m.config.activations?.[l] ?? m.config.activation }, metrics: {} })) };
        return FX.forward(t, x);
    }
    Learn.prediction = prediction;
    const d = (z, a, fn) => fn === 'linear' ? 1 : fn === 'relu' ? Number(z > 0) : fn === 'tanh' ? 1 - a * a : a * (1 - a);
    function evaluate(m) { const y = Learn.targets(m.config), p = Learn.X.map(x => prediction(m, x).events.at(-1).state.prediction[0]); return { p, loss: p.reduce((s, v, i) => s + (v - y[i]) ** 2, 0) / 4, accuracy: p.filter((v, i) => Number(v >= .5) === y[i]).length / 4 }; }
    Learn.evaluate = evaluate;
    function step(m) {
        const before = structuredClone(m), W = m.weights.map(a => a.map(r => r.map(() => 0))), B = m.biases.map(a => a.map(() => 0));
        const beforeMetrics = evaluate(m), y = Learn.targets(m.config);
        const trace = { schema_version: '1.0', algorithm: 'browser_mlp_step', config: structuredClone(m.config), events: [] };
        const emit = (kind, state, metrics = {}) => trace.events.push({ step: trace.events.length, kind, state: structuredClone(state), metrics, provenance: 'browser_recomputed' });
        emit('batch_forward', { inputs: Learn.X, targets: y, prediction: beforeMetrics.p }, { loss_before: beforeMetrics.loss });
        const derivatives = [];
        Learn.X.forEach((x, i) => { const layers = prediction(m, x).events.filter(e => e.kind === 'forward_layer').map(e => e.state); let up = [2 * (beforeMetrics.p[i] - y[i]) / Learn.X.length]; for (let l = layers.length - 1; l >= 0; l--) {
            const a = layers[l], delta = a.outputs.map((v, j) => up[j] * d(a.weighted_sum[j], v, a.activation));
            derivatives.push({ sample: i, layer: l + 1, activation_derivatives: a.outputs.map((v, j) => d(a.weighted_sum[j], v, a.activation)), upstream: up, delta });
            for (let j = 0; j < delta.length; j++) {
                B[l][j] += delta[j];
                for (let k = 0; k < a.inputs.length; k++)
                    W[l][j][k] += delta[j] * a.inputs[k];
            }
            up = a.inputs.map((_, k) => delta.reduce((s, v, j) => s + v * m.weights[l][j][k], 0));
        } });
        const raw = W.flat(2).concat(B.flat()), norm = Math.hypot(...raw);
        if (!Number.isFinite(norm))
            throw Error('Non-finite gradient');
        const clipped = m.config.clip === null ? { clipped: raw, before: norm, after: norm, scale: 1 } : FX.clip(raw, m.config.clip, m.config.clip_mode ?? 'norm');
        emit('backward_batch', { weight_gradients: W, bias_gradients: B, derivatives }, { norm_before: norm });
        emit('gradient_clipping', { raw, clipped: clipped.clipped, scale: clipped.scale, threshold: m.config.clip, mode: m.config.clip_mode ?? 'norm' }, { norm_before: norm, norm_after: clipped.after });
        let k = 0;
        const newW = m.weights.map(a => a.map(r => r.map(v => v - m.config.learning_rate * clipped.clipped[k++]))), newB = m.biases.map(a => a.map(v => v - m.config.learning_rate * clipped.clipped[k++]));
        const next = { ...m, weights: newW, biases: newB, epoch: m.epoch + 1 };
        const afterMetrics = evaluate(next);
        emit('parameter_update', { before: { weights: before.weights, biases: before.biases }, after: { weights: newW, biases: newB }, learning_rate: m.config.learning_rate });
        emit('post_update', { prediction: afterMetrics.p }, { loss_after: afterMetrics.loss, accuracy: afterMetrics.accuracy });
        Object.assign(m, next);
        return trace;
    }
    Learn.step = step;
})(Learn || (Learn = {}));
/// <reference path="learning.ts" />
// One bounded chunk per message, allowing pause/cancel at chunk boundaries.
const workerScope = globalThis;
workerScope.onmessage = (e) => {
    const { model, count, job } = e.data;
    const history = [];
    let trace = null;
    try {
        if (!Number.isInteger(count) || count < 1 || count > 25)
            throw Error('Invalid training chunk');
        for (let i = 0; i < count; i++) {
            trace = Learn.step(model);
            history.push(trace.events.at(-1).metrics.loss_after);
        }
        workerScope.postMessage({ job, model, history, trace });
    }
    catch (error) {
        workerScope.postMessage({ job, model, history, trace, error: String(error) });
    }
};
