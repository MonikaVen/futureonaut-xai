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
var App;
(function (App) {
    const $ = (id) => document.getElementById(id);
    const input = (id) => $(id);
    const manifest = JSON.parse($('manifest').textContent);
    let worker = null, job = 0, remaining = 0, running = false, animation = 0;
    let pairEvidence = null;
    let model, trace = null, forward, stage = 0, history = [], saved = [];
    const fmt = (n) => n.toFixed(5);
    const svg = (tag, attrs, label) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, String(v))); if (label !== undefined)
        e.textContent = label; return e; };
    for (const [key, p] of Object.entries(manifest.parameters)) {
        const label = document.createElement('label');
        label.textContent = p.label;
        const s = document.createElement('select');
        s.id = key;
        for (const value of p.values) {
            const o = document.createElement('option');
            o.value = String(value);
            o.textContent = value === null ? 'Off' : String(value);
            o.selected = value === p.default;
            s.append(o);
        }
        label.append(s);
        $('controls').append(label);
        s.onchange = () => { $('status').textContent = 'Configuration changed. Select Build / reset to apply.'; };
    }
    const layerControls = () => { const el = $('layers'); const previous = Array.from(el.querySelectorAll('select')).map(x => x.value); el.replaceChildren(); for (let i = 0; i < Number(input('depth').value); i++) {
        const row = document.createElement('div');
        row.className = 'split';
        for (const [kind, values, def] of [['width', [1, 2, 3, 4, 6, 8], 4], ['activation', ['tanh', 'relu', 'sigmoid', 'linear'], 'tanh']]) {
            const label = document.createElement('label');
            label.textContent = `Layer ${i + 1} ${kind}`;
            const sel = document.createElement('select');
            sel.id = `${kind}${i}`;
            const wanted = previous[i * 2 + (kind === 'width' ? 0 : 1)] ?? String(def);
            for (const v of values) {
                const o = document.createElement('option');
                o.value = String(v);
                o.textContent = String(v);
                o.selected = String(v) === wanted;
                sel.append(o);
            }
            label.append(sel);
            row.append(label);
            sel.onchange = () => $('status').textContent = 'Configuration changed. Build / reset to apply.';
        }
        el.append(row);
    } };
    input('depth').addEventListener('change', layerControls);
    layerControls();
    const config = () => { const n = Number(input('depth').value); return { layers: [2, ...Array.from({ length: n }, (_, i) => Number(input('width' + i).value)), 1], activation: 'tanh', activations: Array.from({ length: n }, (_, i) => input('activation' + i).value), learning_rate: Number(input('learning_rate').value), clip: input('clip').value === 'null' ? null : Number(input('clip').value), clip_mode: input('clip_mode').value, seed: Number(input('seed').value), dataset: input('dataset').value }; };
    function inspect() { animation++; const x = input('sample').value === 'custom' ? [Number($('x1').value), Number($('x2').value)] : Learn.X[Number(input('sample').value)]; forward = Learn.prediction(model, x); stage = 0; $('detail').textContent = 'Select a visible neuron to inspect its calculation.'; renderNetwork(); }
    function renderNetwork() { const el = $('network'); el.replaceChildren(); const l = forward.events.filter(e => e.kind === 'forward_layer'), vals = [forward.events[0].state.input, ...l.map(e => e.state.outputs)]; const pos = vals.map((a, i) => a.map((_, j) => [55 + i * 650 / (vals.length - 1), 35 + (j + .5) * 220 / a.length])); for (let i = 1; i < pos.length; i++)
        for (let j = 0; j < pos[i].length; j++)
            for (let k = 0; k < pos[i - 1].length; k++) {
                const w = l[i - 1].state.weights[j][k];
                el.append(svg('line', { x1: pos[i - 1][k][0], y1: pos[i - 1][k][1], x2: pos[i][j][0], y2: pos[i][j][1], stroke: w >= 0 ? '#29b6a3' : '#f08a91', 'stroke-width': Math.min(5, .7 + Math.abs(w)), opacity: i <= stage ? .8 : .13 }));
            } for (let i = 0; i < pos.length; i++)
        for (let j = 0; j < pos[i].length; j++) {
            const [x, y] = pos[i][j];
            const g = svg('g', { tabindex: 0, role: 'button', 'aria-label': `Layer ${i}, neuron ${j + 1}` });
            g.append(svg('circle', { cx: x, cy: y, r: 19, fill: i <= stage ? '#244d6a' : '#182637', stroke: i === stage ? '#f8cb72' : '#5a7594', 'stroke-width': 2 }), svg('text', { x, y: y + 4, 'text-anchor': 'middle', fill: '#fff', 'font-size': 10 }, i <= stage ? vals[i][j].toFixed(2) : '—'));
            const view = () => { if (i > stage) {
                $('detail').textContent = 'Advance the prediction to this layer first.';
                return;
            } if (i === 0) {
                $('detail').textContent = `Input ${j + 1}: ${vals[i][j]}`;
                return;
            } const s = l[i - 1].state; $('detail').textContent = `Neuron ${j + 1} · ${s.activation}\n${s.inputs.map((v, k) => `${fmt(v)} × ${fmt(s.weights[j][k])}`).join(' + ')} + ${fmt(s.biases[j])}\nz = ${fmt(s.weighted_sum[j])}\na = ${fmt(s.outputs[j])}`; };
            g.addEventListener('click', view);
            g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                view();
            } });
            el.append(g);
        } $('stage').textContent = `Layer ${stage} / ${vals.length - 1}`; $('result').textContent = stage === vals.length - 1 ? `Prediction: ${fmt(vals.at(-1)[0])} · class ${Number(vals.at(-1)[0] >= .5)}` : 'Prediction hidden until output stage'; }
    function report() { const e = Learn.evaluate(model); $('metrics').textContent = `Epoch ${model.epoch} · MSE ${fmt(e.loss)} · training accuracy ${100 * e.accuracy}%`; $('predictions').textContent = e.p.map((p, i) => `${Learn.X[i].join(', ')} → ${fmt(p)} (target ${Learn.targets(model.config)[i]})`).join('\n'); const el = $('plot'); el.replaceChildren(); const max = Math.max(.001, ...history); el.append(svg('text', { x: 10, y: 12, fill: '#b9cbdf', 'font-size': 10 }, `MSE (max ${max.toFixed(3)})`), svg('text', { x: 630, y: 119, fill: '#b9cbdf', 'font-size': 10, 'text-anchor': 'end' }, `epoch ${model.epoch}`)); el.append(svg('polyline', { points: history.map((v, i) => `${10 + 620 * i / Math.max(1, history.length - 1)},${110 - 95 * v / max}`).join(' '), fill: 'none', stroke: '#5eead4', 'stroke-width': 2 })); renderBoundary(); if (trace) {
        $('operations').textContent = JSON.stringify(trace.events.filter(e => e.kind !== 'batch_forward'), null, 2);
        const c = trace.events.find(e => e.kind === 'gradient_clipping');
        $('gradient').textContent = `${c.state.threshold === null ? 'Clipping disabled' : c.state.mode + ' clipping'} · Raw norm ${fmt(c.metrics.norm_before)} → applied ${fmt(c.metrics.norm_after)}; scale ${c.state.scale === null ? 'not applicable' : fmt(c.state.scale)}`;
    }
    else {
        $('gradient').textContent = 'Train to inspect gradients.';
        $('operations').textContent = 'No training step yet.';
    } }
    function renderBoundary() { const canvas = $('boundary'), ctx = canvas.getContext('2d'); const n = 36, w = canvas.width / n, h = canvas.height / n; for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
            const p = Learn.prediction(model, [i / (n - 1), 1 - j / (n - 1)]).events.at(-1).state.prediction[0];
            ctx.fillStyle = `rgb(${Math.round(35 + 45 * p)},${Math.round(70 + 120 * p)},${Math.round(155 - 30 * p)})`;
            ctx.fillRect(i * w, j * h, w + 1, h + 1);
        } Learn.X.forEach((v, i) => { const x = 10 + v[0] * (canvas.width - 20), y = 10 + (1 - v[1]) * (canvas.height - 20); ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.fillStyle = Learn.targets(model.config)[i] ? '#8ff5d3' : '#91baff'; ctx.fill(); ctx.strokeStyle = '#111827'; ctx.lineWidth = 2; ctx.stroke(); }); }
    function reset() { stop(); model = Learn.init(config()); $('parameterCount').textContent = `${model.config.layers.slice(1).reduce((sum, n, i) => sum + n * (model.config.layers[i] + 1), 0)} trainable parameters`; trace = null; history = [Learn.evaluate(model).loss]; $('status').textContent = `Active architecture ${model.config.layers.join(' – ')} · ${model.config.activations?.join('/') || 'no hidden activation'} · ${model.config.dataset} · seed ${model.config.seed}`; report(); inspect(); }
    function buttons() { for (const id of ['one', 'hundred', 'budget', 'save', 'pair'])
        $(id).disabled = running; $('pause').disabled = !running; }
    function stop() { job++; remaining = 0; running = false; worker?.terminate(); worker = null; buttons(); }
    function train(n) {
        if (running || !Number.isFinite(n) || n <= 0)
            return;
        n = Math.floor(n);
        animation++;
        remaining = Math.min(n, 10000 - model.epoch);
        if (remaining <= 0) {
            $('status').textContent = 'Maximum 10000 epochs per model reached.';
            return;
        }
        const id = ++job;
        running = true;
        buttons();
        $('status').textContent = 'Training in background…';
        const receive = (data) => { if (id !== job)
            return; model = data.model; history.push(...data.history); trace = data.trace ?? trace; remaining -= data.history.length; report(); inspect(); if (data.error) {
            stop();
            $('status').textContent = data.error;
            return;
        } if (remaining > 0) {
            dispatch();
        }
        else {
            stop();
            $('status').textContent = `Training complete at epoch ${model.epoch}.`;
        } };
        const dispatch = () => { if (id !== job)
            return; const count = Math.min(25, remaining); if (worker) {
            worker.postMessage({ job: id, model, count });
        }
        else
            setTimeout(() => { if (id !== job)
                return; const h = []; let t = null; try {
                for (let i = 0; i < count; i++) {
                    t = Learn.step(model);
                    h.push(t.events.at(-1).metrics.loss_after);
                }
                receive({ model, history: h, trace: t });
            }
            catch (e) {
                receive({ model, history: h, trace: t, error: String(e) });
            } }, 0); };
        try {
            const source = $('worker-source').textContent;
            const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
            worker = new Worker(url);
            URL.revokeObjectURL(url);
            worker.onmessage = e => receive(e.data);
            worker.onerror = e => { if (id !== job)
                return; stop(); $('status').textContent = 'Worker failed: ' + e.message; };
        }
        catch {
            worker = null;
        }
        dispatch();
    }
    $('build').onclick = reset;
    $('one').onclick = () => train(1);
    $('hundred').onclick = () => train(100);
    $('budget').onclick = () => train(Math.max(0, Number($('epochs').value) - model.epoch));
    $('pause').onclick = () => { stop(); $('status').textContent = `Paused at epoch ${model.epoch}. Continue with a training button.`; };
    input('sample').onchange = inspect;
    for (const id of ['x1', 'x2'])
        $(id).oninput = () => { input('sample').value = 'custom'; inspect(); };
    $('next').onclick = () => { animation++; stage = Math.min(stage + 1, model.weights.length); renderNetwork(); };
    $('prev').onclick = () => { animation++; stage = Math.max(stage - 1, 0); renderNetwork(); };
    $('play').onclick = () => { const id = ++animation; stage = 0; renderNetwork(); const start = performance.now(), m = model, f = forward; function frame(t) { if (id !== animation || m !== model || f !== forward)
        return; const next = Math.min(model.weights.length, Math.floor((t - start) / 600)); if (next !== stage) {
        stage = next;
        renderNetwork();
    } if (stage < model.weights.length)
        requestAnimationFrame(frame); } requestAnimationFrame(frame); };
    $('save').onclick = () => { const e = Learn.evaluate(model); saved.push({ config: structuredClone(model.config), epoch: model.epoch, loss: e.loss, accuracy: e.accuracy, model: structuredClone(model), loss_history: history.slice() }); $('runs').textContent = saved.map((r, i) => `${i + 1}. ${r.config.layers.join('–')} ${r.config.activations?.join('/') || 'linear output model'} · ${r.config.dataset} · ${r.config.clip_mode} · seed ${r.config.seed} · LR ${r.config.learning_rate} · cap ${r.config.clip ?? 'off'} · ${r.epoch} epochs · MSE ${fmt(r.loss)} · ${r.accuracy * 100}%`).join('\n'); const pass = saved.some(a => a.config.layers.length === 2 && saved.some(b => b.config.layers.length > 2 && b.config.activations?.some(v => v !== 'linear') && a.config.dataset === 'xor' && b.config.dataset === 'xor' && a.epoch === manifest.training_epochs && b.epoch === a.epoch && a.config.seed === b.config.seed && a.config.learning_rate === b.config.learning_rate && a.config.clip === b.config.clip && a.config.clip_mode === b.config.clip_mode && b.accuracy === 1 && b.loss < a.loss)); $('objective').textContent = pass ? 'Evidence check passed: matched nonlinear run outperformed the single-layer baseline. Explain why; this does not certify mastery.' : 'Evidence pending: save matched baseline and nonlinear runs at 1000 epochs.'; };
    $('pair').onclick = () => { const base = Learn.init({ ...config(), clip: null }), clipped = structuredClone(base); clipped.config.clip = .01; clipped.config.clip_mode = 'norm'; const tA = Learn.step(base), tB = Learn.step(clipped); pairEvidence = { unclipped: tA, clipped: tB }; const a = tA.events.find(e => e.kind === 'gradient_clipping'), b = tB.events.find(e => e.kind === 'gradient_clipping'); const ok = a.metrics.norm_before > .01 && b.metrics.norm_after <= .01 + 1e-12 && Math.abs(a.metrics.norm_before - b.metrics.norm_before) < 1e-12; $('pairResult').textContent = `Matched initial parameters · raw ${fmt(a.metrics.norm_before)} · unclipped ${fmt(a.metrics.norm_after)} · clipped ${fmt(b.metrics.norm_after)} · cap 0.01. ${ok ? 'Constraint demonstrated.' : 'No active clipping; change seed/architecture.'}`; };
    $('export').onclick = () => { const a = document.createElement('a'); const u = URL.createObjectURL(new Blob([JSON.stringify({ manifest_id: manifest.id, model, forward, training_step: trace, loss_history: history, clipping_pair: pairEvidence, runs: saved, hypothesis: $('hypothesis').value, reflection: $('reflection').value }, null, 2)], { type: 'application/json' })); a.href = u; a.download = 'futureonaut-evidence.json'; a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000); };
    reset();
})(App || (App = {}));
