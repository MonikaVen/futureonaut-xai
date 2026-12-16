"use strict";
/* Advanced catalogue: recorded Python computations, plus two live browser labs. */
var AdvancedAcademy;
(function (AdvancedAcademy) {
    const data = JSON.parse(document.getElementById('advanced-data').textContent);
    const $ = (id) => document.getElementById(id);
    const node = (tag, s) => { const a = document.createElement(tag); if (s !== undefined)
        a.textContent = s; return a; };
    let lab = data.manifest.labs[0], trace, index = 0, timer;
    let origin = 'Recorded Python run';
    let settings = {};
    const fmt = (n) => Math.abs(n) < 1e-4 && n !== 0 ? n.toExponential(3) : Number(n.toFixed(5)).toString();
    function stop() { if (timer !== undefined)
        clearInterval(timer); timer = undefined; $('play').textContent = 'Play'; }
    function render() { const e = trace.events[index]; $('origin').textContent = origin + ' • ' + trace.algorithm + ' • ' + JSON.stringify(trace.config); $('position').textContent = `${index + 1} / ${trace.events.length} — ${e.kind}`; $('seek').value = String(index); $('state').textContent = JSON.stringify(e.state, null, 2); $('explanation').textContent = e.explanation || ''; const m = $('metrics'); m.replaceChildren(); for (const [k, v] of Object.entries(e.metrics)) {
        const d = node('div');
        d.append(node('small', k), node('strong', fmt(v)));
        m.append(d);
    } const host = $('chart'); host.replaceChildren(); const all = trace.events.slice(0, index + 1); const keys = [...new Set(all.flatMap(a => Object.keys(a.metrics)))]; const metric = $('metric').value || keys[0]; const pts = all.filter(a => Number.isFinite(a.metrics[metric])).map(a => [a.step, a.metrics[metric]]); const groups = new Map(); for (const a of all.filter(a => Number.isFinite(a.metrics[metric]))) {
        const key = String(a.state.optimizer ?? a.state.algorithm ?? 'trace');
        if (!groups.has(key))
            groups.set(key, []);
        groups.get(key).push([a.step, a.metrics[metric]]);
    } if (!pts.length) {
        host.append(node('p', 'No selected scalar metric at this step. Inspect the raw evidence below.'));
        return;
    } const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg'); svg.setAttribute('viewBox', '0 0 640 240'); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', `Trace plot ${metric}`); host.append(svg); const min = Math.min(...pts.map(p => p[1])), max = Math.max(...pts.map(p => p[1])), xx = (x) => 50 + 560 * x / Math.max(1, trace.events.length - 1), yy = (y) => 195 - 160 * (y - min) / (max - min || 1); function add(tag, a, text) { const e = document.createElementNS(ns, tag); Object.entries(a).forEach(([k, v]) => e.setAttribute(k, String(v))); if (text)
        e.textContent = text; svg.append(e); } for (let j = 0; j < 5; j++) {
        const v = min + (max - min) * j / 4;
        add('line', { x1: 50, x2: 610, y1: yy(v), y2: yy(v), stroke: '#35516b' });
        add('text', { x: 45, y: yy(v) + 4, 'text-anchor': 'end', fill: '#b9cddd', 'font-size': 10 }, fmt(v));
    } let groupIndex = 0; for (const [name, series] of groups) {
        const color = ['#59d9c3', '#79adff', '#e7b45b', '#c5a5ff'][groupIndex % 4];
        add('polyline', { points: series.map(p => `${xx(p[0])},${yy(p[1])}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 2 });
        for (const p of series)
            add('circle', { cx: xx(p[0]), cy: yy(p[1]), r: 3, fill: color });
        if (groups.size > 1)
            add('text', { x: 55 + groupIndex * 135, y: 15, fill: color, 'font-size': 11 }, name);
        groupIndex++;
    } add('text', { x: 320, y: 227, fill: '#b9cddd', 'text-anchor': 'middle', 'font-size': 12 }, metric + ' by trace event'); }
    function load(t, label) { if (t.schema_version !== '1.0' || !Array.isArray(t.events) || !t.events.length || t.events.length > 10000 || t.events.some(e => !e.state || !e.metrics || !Object.values(e.metrics).every(Number.isFinite)))
        throw Error('Invalid or too large trace'); stop(); trace = t; origin = label; index = 0; $('seek').max = String(t.events.length - 1); const select = $('metric'); select.replaceChildren(); for (const k of [...new Set(t.events.flatMap(e => Object.keys(e.metrics)))]) {
        const op = node('option', k);
        op.value = k;
        select.append(op);
    } render(); }
    function live() { const events = []; const emit = (kind, state, metrics) => events.push({ kind, step: events.length, state, metrics, provenance: 'observed_computation' }); if (lab.id === 'probability') {
        const p = settings.prior, s = settings.sensitivity, f = settings.false_positive;
        const ev = p * s + (1 - p) * f;
        emit('bayes', { prior: p, sensitivity: s, false_positive: f, evidence: ev }, { posterior: p * s / ev });
    }
    else if (lab.id === 'optimizers') {
        for (const name of ['sgd', 'momentum', 'adam', 'adamw']) {
            let w = [3, -2], m = [0, 0], v = [0, 0];
            for (let i = 1; i <= settings.steps; i++) {
                const g = [w[0], 10 * w[1]], old = [...w], rate = settings.lr * (i > settings.steps / 2 ? .5 : 1);
                let u = g;
                if (name === 'momentum') {
                    m = m.map((a, j) => .9 * a + g[j]);
                    u = m;
                }
                if (name === 'adam' || name === 'adamw') {
                    m = m.map((a, j) => .9 * a + .1 * g[j]);
                    v = v.map((a, j) => .999 * a + .001 * g[j] ** 2);
                    u = m.map((a, j) => a / (1 - .9 ** i) / (Math.sqrt(v[j] / (1 - .999 ** i)) + 1e-8));
                }
                w = w.map((a, j) => a - rate * u[j] - (name === 'adamw' ? rate * .01 * a : 0));
                emit('optimizer_update', { optimizer: name, epoch: i, old, gradient: g, first_moment_or_velocity: m.slice(), second_moment: v.slice(), new: w, learning_rate: rate }, { loss: .5 * (w[0] ** 2 + 10 * w[1] ** 2) });
            }
        }
    }
    else
        return; load({ schema_version: '1.0', algorithm: lab.id + '_browser', config: { ...settings, noise: 0 }, events }, 'Live browser computation (Bayes or noiseless optimiser subset)'); }
    function choose(id) { lab = data.manifest.labs.find(a => a.id === id); $('title').textContent = lab.title; $('scope').textContent = lab.scope; $('lecture').textContent = lab.lecture; $('exercises').replaceChildren(...lab.exercises.map(x => node('li', x))); $('papers').replaceChildren(); for (const p of lab.papers) {
        const a = node('a', p.title);
        a.href = p.url;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        const l = node('li');
        l.append(a);
        $('papers').append(l);
    } settings = {}; $('controls').replaceChildren(); const liveLab = ['probability', 'optimizers'].includes(lab.id); for (const [k, values] of Object.entries(lab.parameters)) {
        if (liveLab && k === 'seed')
            continue;
        const select = node('select');
        const defaultValue = Number(data.traces[id].config[k] ?? values[0]);
        settings[k] = values.includes(defaultValue) ? defaultValue : values[0];
        for (const v of values) {
            const o = node('option', String(v));
            o.value = String(v);
            o.selected = v === settings[k];
            select.append(o);
        }
        const l = node('label', k);
        l.append(select);
        $('controls').append(l);
        select.onchange = () => { settings[k] = Number(select.value); command(); };
    } function command() { $('command').textContent = `python -m futureonaut_xai.advanced ${lab.id} --config '${JSON.stringify(settings)}'`; } command(); $('live').hidden = !liveLab; load(data.traces[id], 'Recorded Python default run'); }
    const menu = $('lab');
    for (const l of data.manifest.labs) {
        const o = node('option', `W${l.week} · ${l.title}`);
        o.value = l.id;
        menu.append(o);
    }
    menu.onchange = () => choose(menu.value);
    $('live').onclick = live;
    $('default').onclick = () => load(data.traces[lab.id], 'Recorded Python default run');
    $('prev').onclick = () => { index = Math.max(0, index - 1); render(); };
    $('next').onclick = () => { index = Math.min(trace.events.length - 1, index + 1); render(); };
    $('last').onclick = () => { index = trace.events.length - 1; render(); };
    $('seek').oninput = () => { index = Number($('seek').value); render(); };
    $('metric').onchange = render;
    $('play').onclick = () => { if (timer !== undefined) {
        stop();
        return;
    } if (index === trace.events.length - 1)
        index = 0; $('play').textContent = 'Pause'; timer = window.setInterval(() => { if (index >= trace.events.length - 1) {
        stop();
        return;
    } index++; render(); }, 250); };
    $('export').onclick = () => { const a = node('a'); const u = URL.createObjectURL(new Blob([JSON.stringify({ trace, reflection: $('reflection').value }, null, 2)], { type: 'application/json' })); a.href = u; a.download = lab.id + '-evidence.json'; a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000); };
    $('import').onchange = async () => { try {
        const f = $('import').files?.[0];
        if (!f || f.size > 20e6)
            throw Error('File must be less than 20 MB');
        const v = JSON.parse(await f.text());
        load(v.trace ?? v, 'Imported computation trace');
    }
    catch (e) {
        $('origin').textContent = String(e);
    } };
    choose(lab.id);
})(AdvancedAcademy || (AdvancedAcademy = {}));
