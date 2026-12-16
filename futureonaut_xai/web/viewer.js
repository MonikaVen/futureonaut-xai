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
var FX;
(function (FX) {
    const $ = (id) => document.getElementById(id);
    const fmt = (v) => Number.isFinite(v) ? Number(v.toPrecision(5)).toString() : String(v);
    const svgNS = 'http://www.w3.org/2000/svg';
    function el(tag, attrs, parent) { const n = document.createElementNS(svgNS, tag); for (const [k, v] of Object.entries(attrs))
        n.setAttribute(k, String(v)); parent.append(n); return n; }
    function txt(parent, x, y, value, attrs = {}) { const n = el('text', { x, y, 'text-anchor': 'middle', ...attrs }, parent); n.textContent = value; return n; }
    function line(p, x1, y1, x2, y2, attrs = {}) { return el('line', { x1, y1, x2, y2, ...attrs }, p); }
    function mount() {
        let sources = JSON.parse($('fx-data').textContent || '{}');
        let trace;
        let original;
        let index = 0, neuron = 0, timer;
        let live = false;
        const select = $('trace-select'), seek = $('seek'), speed = $('speed');
        const svg = document.getElementById('diagram');
        function stop() { if (timer !== undefined)
            window.clearInterval(timer); timer = undefined; $('play').textContent = 'Play'; }
        function load(name) { stop(); original = FX.validate(sources[name]); trace = original; index = 0; neuron = 0; live = false; setupInputs(); render(); }
        function options() { select.replaceChildren(); Object.keys(sources).forEach(name => { const o = document.createElement('option'); o.textContent = name; o.value = name; select.append(o); }); }
        function setupInputs() {
            const root = $('live-inputs');
            root.replaceChildren();
            const l = original.events.find(e => e.kind === 'forward_layer');
            if (l) {
                const inputs = [];
                l.state.inputs.forEach((v, i) => { const label = document.createElement('label'); label.textContent = `Input ${i + 1} `; const a = document.createElement('input'); a.type = 'number'; a.step = '0.1'; a.value = String(v); a.setAttribute('aria-label', `Input ${i + 1}`); label.append(a); root.append(label); inputs.push(a); });
                const b = document.createElement('button');
                b.textContent = 'Recompute prediction';
                b.onclick = () => { try {
                    if (inputs.some(a => a.value.trim() === ''))
                        throw Error('Enter all input values');
                    trace = FX.forward(original, inputs.map(a => Number(a.value)));
                    live = true;
                    index = trace.events.length - 1;
                    stop();
                    render();
                }
                catch (e) {
                    $('error').textContent = String(e);
                } };
                root.append(b);
            }
            if (original.algorithm === 'gradient_clipping') {
                const g = Object.values(original.events[0].state.raw_gradients).flat(Infinity);
                const a = document.createElement('input');
                a.type = 'number';
                a.min = '.001';
                a.step = '.1';
                a.value = String(original.events[0].state.threshold);
                a.setAttribute('aria-label', 'Clipping threshold');
                const m = document.createElement('select');
                m.setAttribute('aria-label', 'Clipping mode');
                ['norm', 'value'].forEach(v => { const o = document.createElement('option'); o.value = v; o.textContent = v; m.append(o); });
                m.value = original.events[0].state.mode;
                const b = document.createElement('button');
                b.textContent = 'Recompute clipping';
                b.onclick = () => { try {
                    const r = FX.clip(g, Number(a.value), m.value);
                    trace = { ...original, events: [{ step: 0, kind: 'gradient_clipping', state: { raw_gradients: { vector: r.raw }, clipped_gradients: { vector: r.clipped }, threshold: Number(a.value), mode: m.value, scale: r.scale }, metrics: { norm_before: r.before, norm_after: r.after }, provenance: 'browser_recomputed' }] };
                    live = true;
                    index = 0;
                    render();
                }
                catch (e) {
                    $('error').textContent = String(e);
                } };
                root.append('Threshold ', a, m, b);
            }
        }
        function network(t, e) {
            const layers = t.events.filter(x => x.kind === 'forward_layer');
            if (!layers.length)
                return false;
            const widths = [layers[0].state.inputs.length, ...layers.map(x => x.state.outputs.length)];
            if (widths.some(n => n > 16) || widths.length > 10) {
                txt(svg, 400, 180, 'Network too large for node-level view; inspect event data.');
                return true;
            }
            const current = e.kind === 'input' ? 0 : e.kind === 'forward_layer' ? e.state.layer : widths.length - 1;
            const x = (l) => 80 + l * 640 / (widths.length - 1);
            const y = (l, j) => 65 + (j + 1) * 245 / (widths[l] + 1);
            const vals = [layers[0].state.inputs, ...layers.map(k => k.state.outputs)];
            layers.forEach((k, i) => { k.state.weights.forEach((row, j) => row.forEach((w, h) => { const selected = current === i + 1 && neuron === j; const edge = line(svg, x(i), y(i, h), x(i + 1), y(i + 1, j), { stroke: w >= 0 ? '#55dfcb' : '#ff829c', 'stroke-width': Math.min(5, 1 + Math.abs(w)), opacity: i + 1 > current ? .09 : selected ? .95 : .3, class: selected ? 'signal' : '' }); const title = el('title', {}, edge); title.textContent = `weight ${fmt(w)}, product ${fmt(k.state.contributions[j][h])}`; })); });
            widths.forEach((n, l) => { txt(svg, x(l), 34, l === 0 ? 'Inputs' : l === widths.length - 1 ? 'Output' : `Layer ${l}`, { class: 'label' }); for (let j = 0; j < n; j++) {
                const c = el('circle', { cx: x(l), cy: y(l, j), r: Math.min(25, 100 / (n + 1)), fill: l <= current ? '#193a58' : '#182238', stroke: l === current && j === neuron ? '#ffc76e' : '#7499cb', 'stroke-width': l === current && j === neuron ? 3 : 1.5, tabindex: 0, role: 'button', 'aria-label': `Layer ${l}, neuron ${j + 1}` }, svg);
                const pick = () => { if (l > 0) {
                    index = trace.events.findIndex(k => k.kind === 'forward_layer' && k.state.layer === l);
                    neuron = j;
                    stop();
                    render();
                } };
                c.addEventListener('click', pick);
                c.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') {
                    ev.preventDefault();
                    pick();
                } });
                txt(svg, x(l), y(l, j) + 4, l <= current ? fmt(vals[l][j]) : '…', { 'pointer-events': 'none', 'font-size': 10 });
            } });
            if (e.kind === 'forward_layer') {
                const s = e.state;
                neuron = Math.min(neuron, s.outputs.length - 1);
                $('detail').textContent = `Neuron ${neuron + 1}: ${s.inputs.map((v, i) => `${fmt(v)} × ${fmt(s.weights[neuron][i])}`).join(' + ')} + ${fmt(s.biases[neuron])} = ${fmt(s.weighted_sum[neuron])}; ${s.activation} → ${fmt(s.outputs[neuron])}`;
            }
            else if (e.kind === 'prediction')
                $('detail').textContent = 'Prediction: ' + JSON.stringify(e.state.prediction) + (e.state.predicted_class === undefined ? '' : ` · class ${e.state.predicted_class}`);
            return true;
        }
        function chart(points, label) { if (!points.length)
            return; const lo = Math.min(...points), hi = Math.max(...points), span = hi - lo || 1; line(svg, 60, 320, 750, 320, { stroke: '#64748b' }); line(svg, 60, 40, 60, 320, { stroke: '#64748b' }); const coords = points.map((v, i) => [60 + i * 690 / Math.max(1, points.length - 1), 320 - (v - lo) / span * 270]); el('polyline', { points: coords.map(p => p.join(',')).join(' '), fill: 'none', stroke: '#65c8ff', 'stroke-width': 2.5 }, svg); txt(svg, 400, 22, label); txt(svg, 40, 48, fmt(hi), { 'font-size': 10 }); txt(svg, 40, 320, fmt(lo), { 'font-size': 10 }); const p = coords[label.startsWith('Predicted state') ? coords.length - 1 : Math.min(index, coords.length - 1)]; el('circle', { cx: p[0], cy: p[1], r: 6, fill: '#ffc76e' }, svg); }
        function bars(raw, clipped, label = 'Original (blue) · clipped (teal)') { const n = Math.min(raw.length, 24), m = Math.max(1, ...raw.map(Math.abs), ...clipped.map(Math.abs)); line(svg, 40, 180, 760, 180, { stroke: '#94a3b8' }); for (let i = 0; i < n; i++) {
            const x = 50 + i * 700 / n, w = Math.min(18, 300 / n);
            [raw[i], clipped[i]].forEach((v, j) => { const h = v / m * 135; el('rect', { x: x + j * w, y: h >= 0 ? 180 - h : 180, width: w - 2, height: Math.abs(h), fill: j ? '#55dfcb' : '#7499ef', class: 'bar' }, svg); });
            txt(svg, x + w, 335, String(i + 1), { 'font-size': 11 });
        } txt(svg, 400, 20, label + (raw.length > 24 ? ' · first 24 components' : '')); }
        function heat(matrix) { const nr = Math.min(16, matrix.length), nc = Math.min(16, matrix[0].length), sz = Math.min(45, 260 / nr, 650 / nc), max = Math.max(.000001, ...matrix.flat().map(Math.abs)); for (let i = 0; i < nr; i++)
            for (let j = 0; j < nc; j++) {
                const v = matrix[i][j];
                el('rect', { x: 80 + j * sz, y: 48 + i * sz, width: sz - 2, height: sz - 2, fill: v >= 0 ? '#8f8bff' : '#ff829c', opacity: .12 + .88 * Math.abs(v) / max }, svg);
                if (sz >= 27)
                    txt(svg, 80 + j * sz + sz / 2, 48 + i * sz + sz / 2 + 4, fmt(v), { 'font-size': 10 });
            } txt(svg, 400, 22, 'Rows × columns · signed magnitude'); }
        function render() {
            const e = trace.events[index];
            $('error').textContent = '';
            $('event-title').textContent = `${index + 1}/${trace.events.length} · ${e.kind.replace(/_/g, ' ')}`;
            $('algorithm').textContent = trace.algorithm;
            $('provenance').textContent = live ? 'Browser recomputation from Python-exported parameters' : select.value.startsWith('Imported:') ? 'Imported trace · provenance not independently verified' : 'Recorded Python computation';
            seek.max = String(trace.events.length - 1);
            seek.value = String(index);
            $('detail').textContent = e.explanation || '';
            $('equation').textContent = e.equation || '';
            $('metrics').textContent = Object.entries(e.metrics).map(([k, v]) => `${k}: ${fmt(v)}`).join('  ·  ');
            $('raw').textContent = JSON.stringify(e.state, null, 2);
            svg.replaceChildren();
            if (network(trace, e))
                return;
            if (e.kind === 'gradient_clipping') {
                bars(Object.values(e.state.raw_gradients).flat(Infinity), Object.values(e.state.clipped_gradients).flat(Infinity));
                return;
            }
            if (e.kind === 'backward_layer') {
                heat(e.state.weight_gradient);
                $('detail').textContent = 'Weight gradient matrix; inspect activation derivatives and delta below.';
                return;
            }
            if (e.kind === 'batch_forward') {
                const a = e.state.activations;
                heat(a[a.length - 1]);
                return;
            }
            if (e.kind === 'parameter_update') {
                const d = Object.values(e.state.raw_gradients).flat(Infinity);
                const a = Object.values(e.state.applied_gradients).flat(Infinity);
                bars(d, a);
                return;
            }
            const matrix = e.state.weights ?? e.state.scores ?? e.state.output;
            if (Array.isArray(matrix) && matrix.length && Array.isArray(matrix[0]) && typeof matrix[0][0] === 'number') {
                heat(matrix);
                return;
            }
            if (e.kind === 'candidate_rollout') {
                const points = e.state.predicted_states.map(s => s[0]);
                chart(points, 'Predicted state 1 (not observed)');
                return;
            }
            if (e.kind === 'predicted_transition') {
                bars(e.state.before, e.state.predicted, 'Before (blue) · predicted (teal)');
                $('detail').textContent = 'State before (blue) and predicted next state (teal).';
                return;
            }
            const keys = ['loss_after', 'loss', 'validation_mse', 'predicted_return', 'norm_after'];
            const metric = keys.find(k => trace.events.some(v => k in v.metrics));
            if (metric) {
                chart(trace.events.filter(v => metric in v.metrics).map(v => v.metrics[metric]), metric);
                return;
            }
            txt(svg, 400, 180, 'Inspect the computational evidence below.');
        }
        function move(delta) { index = Math.max(0, Math.min(trace.events.length - 1, index + delta)); neuron = 0; render(); }
        $('prev').onclick = () => { stop(); move(-1); };
        $('next').onclick = () => { stop(); move(1); };
        $('reset').onclick = () => load(select.value);
        seek.oninput = () => { stop(); index = Number(seek.value); neuron = 0; render(); };
        select.onchange = () => load(select.value);
        $('play').onclick = () => { if (timer !== undefined) {
            stop();
            return;
        } if (index === trace.events.length - 1) {
            index = 0;
            render();
        } $('play').textContent = 'Pause'; timer = window.setInterval(() => { if (index >= trace.events.length - 1) {
            stop();
            return;
        } move(1); }, Number(speed.value)); };
        speed.onchange = () => stop();
        $('import').onchange = async (ev) => { try {
            const file = ev.target.files?.[0];
            if (!file)
                return;
            if (file.size > 20000000)
                throw Error('Trace limit: 20 MB');
            const t = FX.validate(JSON.parse(await file.text()));
            const name = `Imported: ${file.name}`;
            sources[name] = t;
            options();
            select.value = name;
            load(name);
        }
        catch (e) {
            $('error').textContent = String(e);
        } };
        options();
        if (select.value)
            load(select.value);
        else
            $('error').textContent = 'No traces supplied.';
    }
    if (typeof document !== 'undefined')
        document.addEventListener('DOMContentLoaded', mount);
})(FX || (FX = {}));
