"use strict";
/* Teaching-scale algorithms. Each event records executed computations, not scripted results. */
var Academy;
(function (Academy) {
    const mean = (x) => x.reduce((s, v) => s + v, 0) / x.length;
    const sum = (x) => x.reduce((s, v) => s + v, 0);
    const dot = (a, b) => sum(a.map((x, i) => x * b[i]));
    const range = (n) => Array.from({ length: n }, (_, i) => i);
    const sigmoid = (x) => 1 / (1 + Math.exp(-x));
    const mse = (a, b) => mean(a.map((x, i) => (x - b[i]) ** 2));
    const argmax = (x) => x.indexOf(Math.max(...x));
    const argmin = (x) => x.indexOf(Math.min(...x));
    const dist = (a, b) => sum(a.map((x, i) => (x - b[i]) ** 2));
    function rng(seed) { let s = seed >>> 0; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }
    Academy.rng = rng;
    const line = (...series) => ({ kind: 'line', series });
    const scatter = (...series) => ({ kind: 'scatter', series });
    const matrix = (m) => ({ kind: 'matrix', matrix: m });
    const bars = (labels, values) => ({ kind: 'bars', labels, values });
    const text = (s) => ({ kind: 'text', text: s });
    const N = (p, k) => Number(p[k]);
    const S = (p, k) => String(p[k]);
    function solve(A, b) { const M = A.map((r, i) => [...r, b[i]]), n = b.length; for (let i = 0; i < n; i++) {
        let k = i;
        for (let j = i + 1; j < n; j++)
            if (Math.abs(M[j][i]) > Math.abs(M[k][i]))
                k = j;
        [M[i], M[k]] = [M[k], M[i]];
        const q = M[i][i];
        if (Math.abs(q) < 1e-12)
            throw Error('Singular system');
        M[i] = M[i].map(x => x / q);
        for (let j = 0; j < n; j++)
            if (j !== i) {
                const f = M[j][i];
                M[j] = M[j].map((x, z) => x - f * M[i][z]);
            }
    } return M.map(r => r[n]); }
    const fit = (X, y, ridge = 0) => { const d = X[0].length; return solve(range(d).map(i => range(d).map(j => sum(X.map(r => r[i] * r[j])) + (i === j ? ridge : 0))), range(d).map(i => sum(X.map((r, j) => r[i] * y[j])))); };
    // Single-channel, fixed-kernel TCN teaching runtime. Current-to-past taps.
    function tcnForward(x, k, blocks, dilated, perBlock, activation, residual) {
        if (!x.length || !x.every(Number.isFinite) || !Number.isInteger(k) || k < 1 || k > 16 || !Number.isInteger(blocks) || blocks < 1 || blocks > 8 || ![1, 2].includes(perBlock) || !['linear', 'relu', 'tanh'].includes(activation))
            throw Error('Invalid TCN configuration');
        let a = [...x], rf = 1, offsets = [0];
        const kernel = range(k).map(() => 1 / k), stages = [];
        for (let b = 0; b < blocks; b++) {
            const d = dilated ? 2 ** b : 1, skip = [...a];
            for (let c = 0; c < perBlock; c++) {
                const previous = [...a], taps = x.map((_, t) => range(k).map(j => t - j * d));
                const z = taps.map(row => sum(row.map((idx, j) => (previous[idx] ?? 0) * kernel[j])));
                a = z.map(v => activation === 'relu' ? Math.max(0, v) : activation === 'tanh' ? Math.tanh(v) : v);
                rf += (k - 1) * d;
                offsets = [...new Set(offsets.flatMap(o => range(k).map(j => o + j * d)))].sort((a, b) => a - b);
                stages.push({ kind: 'tcn_convolution', state: { block: b + 1, convolution: c + 1, dilation: d, kernel, input: previous, tap_indices: taps, preactivation: z, output: a }, output: a, rf });
            }
            if (residual) {
                a = a.map((v, t) => v + skip[t]);
                stages.push({ kind: 'tcn_residual', state: { block: b + 1, skip, output: a }, output: a, rf });
            }
        }
        return { output: a, receptive_field: rf, offsets, stages };
    }
    Academy.tcnForward = tcnForward;
    function run(week, p) {
        const t = { schema_version: '1.0', algorithm: `academy_week_${week}`, config: { ...p }, events: [] };
        function emit(kind, state, metrics, equation, explanation, view) { t.events.push(JSON.parse(JSON.stringify({ step: t.events.length, kind, state, metrics, equation, explanation, provenance: 'observed_computation', view }))); }
        const random = rng(N(p, 'seed') || 42);
        if (week === 1) {
            const samples = range(100).map(() => { const x = random() * 2 - 1, y = random() * 2 - 1; return { x, y, label: x + y > 0.15 ? 1 : 0 }; });
            const train = samples.slice(0, 60), test = samples.slice(60);
            let w = [0, 0, 0];
            for (let epoch = 0; epoch < 100; epoch++) {
                const g = [0, 0, 0];
                train.forEach(r => { const f = [1, r.x, r.y], e = sigmoid(dot(w, f)) - r.label; f.forEach((v, i) => g[i] += e * v / train.length); });
                w = w.map((v, i) => v - .5 * g[i]);
                if (epoch % 20 === 19)
                    emit('learn_policy', { epoch: epoch + 1, weights: w, gradient: g }, { training_accuracy: mean(train.map(r => +(+(dot(w, [1, r.x, r.y]) >= 0) === r.label))) }, 'w ← w − η∇L', 'Learn a logistic decision rule from labelled observations.', bars(['bias', 'x', 'y'], w));
            }
            const outcomes = test.map(r => { const label = r.x + r.y > N(p, 'shift') + .15 ? 1 : 0; return { ...r, label, rule: +(r.x > N(p, 'threshold')), learned: +(dot(w, [1, r.x, r.y]) >= 0) }; });
            const ra = mean(outcomes.map(r => +(r.rule === r.label))), la = mean(outcomes.map(r => +(r.learned === r.label)));
            emit('evaluate_agents', { weights: w, held_out: outcomes }, { rule_accuracy: ra, learned_accuracy: la }, 'accuracy = correct / total', 'Held-out observations; shift changes the target rule only.', bars(['rule', 'learned'], [ra, la]));
        }
        else if (week === 2) {
            let x = 4;
            const history = [];
            for (let i = 0; i < 30; i++) {
                const g = 2 * N(p, 'curvature') * x, cap = N(p, 'clip'), applied = cap > 0 ? Math.max(-cap, Math.min(cap, g)) : g;
                const next = x - N(p, 'rate') * applied;
                history.push([i, N(p, 'curvature') * x * x]);
                emit('gradient_step', { x, gradient: g, applied, next }, { loss: N(p, 'curvature') * x * x, gradient_norm: Math.abs(g), applied_norm: Math.abs(applied) }, 'g=2ax; x′=x−ηg′', 'Clipping bounds the update, not necessarily the loss.', line({ label: 'loss', points: history }));
                x = next;
            }
        }
        else if (week === 3) {
            const n = 7, goal = 48, blocked = new Set([8, 15, 22, 29, 30, 31, 32, 33, 12, 19]);
            if (S(p, 'maze') === 'open')
                blocked.clear();
            const h = (s) => Math.abs(s % 7 - 6) + Math.abs(Math.floor(s / 7) - 6);
            let open = [0];
            const cost = { 0: 0 }, parent = {}, closed = new Set();
            const grid = (path = []) => range(n).map(y => range(n).map(x => { const s = y * n + x; return path.includes(s) ? 4 : s === goal ? 5 : blocked.has(s) ? -1 : closed.has(s) ? 2 : open.includes(s) ? 1 : 0; }));
            let path = [];
            while (open.length) {
                if (S(p, 'method') === 'astar')
                    open.sort((a, b) => cost[a] + N(p, 'weight') * h(a) - cost[b] - N(p, 'weight') * h(b));
                const s = open.shift();
                if (closed.has(s))
                    continue;
                closed.add(s);
                if (s === goal) {
                    path = [s];
                    while (path[0] !== 0)
                        path.unshift(parent[path[0]]);
                    break;
                }
                const neighbors = [s % 7 > 0 ? s - 1 : -1, s % 7 < 6 ? s + 1 : -1, s >= 7 ? s - 7 : -1, s < 42 ? s + 7 : -1];
                for (const v of neighbors)
                    if (v >= 0 && !blocked.has(v) && !closed.has(v) && (!(v in cost) || cost[s] + 1 < cost[v])) {
                        cost[v] = cost[s] + 1;
                        parent[v] = s;
                        if (!open.includes(v))
                            open.push(v);
                    }
                emit('expand', { node: s, frontier: open, visited: [...closed], g: cost[s], h: h(s) }, { expanded: closed.size }, 'f(n)=g(n)+w h(n)', 'BFS uses FIFO; A* uses a weighted Manhattan priority.', matrix(grid()));
            }
            emit('path', { path, blocked: [...blocked] }, { expanded: closed.size, path_length: path.length ? path.length - 1 : -1 }, 'cost = number of moves', 'Grid values: -1 wall, 0 unseen, 1 frontier, 2 expanded, 4 path, 5 goal.', matrix(grid(path)));
            const facts = new Set(['sensor', 'power']);
            if (S(p, 'premise') === 'missing')
                facts.delete('power');
            const rules = [{ if: ['sensor', 'power'], then: 'ready' }, { if: ['ready'], then: 'inspect' }];
            let changed = true;
            while (changed) {
                changed = false;
                for (const rule of rules)
                    if (!facts.has(rule.then) && rule.if.every(f => facts.has(f))) {
                        facts.add(rule.then);
                        changed = true;
                        emit('derive', { rule, facts: [...facts] }, { facts: facts.size }, 'A ∧ B ⇒ C', 'Fire only a rule whose premises are known.', text([...facts].join(' → ')));
                    }
            }
            emit('logic_result', { facts: [...facts], rules }, { inspection_derivable: +facts.has('inspect'), expanded: closed.size, path_length: path.length ? path.length - 1 : -1 }, 'forward chaining to fixed point', 'Missing premises do not imply their negation.', text([...facts].join(', ')));
        }
        else if (week === 4 || week === 6) {
            const noise = N(p, 'noise'), n = week === 4 ? 30 : 16;
            const xs = range(n).map(i => -1 + 2 * i / (n - 1));
            const target = (x) => week === 4 ? 1 + 2 * x : Math.sin(3 * x);
            const ys = xs.map(x => target(x) + noise * (random() * 2 - 1));
            const vx = range(81).map(i => -1 + 2 * i / 80), vy = vx.map(x => target(x) + noise * (random() * 2 - 1));
            const degs = week === 4 ? [1] : range(N(p, 'degree')).map(i => i + 1);
            const trainErrors = [], validationErrors = [];
            for (const d of degs) {
                const features = (x) => range(d + 1).map(j => Math.cos(j * Math.acos(Math.max(-1, Math.min(1, x)))));
                const w = fit(xs.map(features), ys, week === 4 ? 0 : N(p, 'ridge'));
                const predict = (x) => dot(w, features(x));
                const tr = mse(ys, xs.map(predict)), va = mse(vy, vx.map(predict));
                trainErrors.push([d, tr]);
                validationErrors.push([d, va]);
                emit('fit_regression', { degree: d, coefficients: w, train_x: xs, train_y: ys, validation_x: vx, validation_y: vy, predicted: vx.map(predict) }, { train_mse: tr, validation_mse: va }, 'min ||Φw−y||² + λ||w||²', 'Chebyshev basis; held-out noisy validation data are fixed across degrees.', scatter({ label: 'train', points: xs.map((x, i) => [x, ys[i]]) }, { label: 'validation', points: vx.map((x, i) => [x, vy[i]]) }, { label: 'prediction', points: vx.map(x => [x, predict(x)]) }));
            }
            if (week === 6) {
                const best = argmin(validationErrors.map(r => r[1]));
                emit('evaluation_summary', { train_errors: trainErrors, validation_errors: validationErrors, selected_degree: degs[best] }, { selected_degree: degs[best], train_mse: trainErrors[best][1], validation_mse: validationErrors[best][1] }, 'degree*=argmin validation MSE', 'Select using validation, not training. A fresh test split is still required.', line({ label: 'training MSE', points: trainErrors }, { label: 'validation MSE', points: validationErrors }));
            }
            if (week === 4) {
                const train = range(80).map(() => { const a = random() * 2 - 1, b = random() * 2 - 1; return { f: [1, a, b], y: +(a + b > 0) }; });
                let w = [0, 0, 0];
                for (let i = 0; i < 150; i++) {
                    const g = w.map((_, j) => mean(train.map(r => (sigmoid(dot(w, r.f)) - r.y) * r.f[j])));
                    w = w.map((v, j) => v - .5 * g[j]);
                }
                const held = range(40).map(() => { const a = random() * 2 - 1, b = random() * 2 - 1; return { f: [1, a, b], y: +(a + b > 0) }; });
                const pred = held.map(r => +(sigmoid(dot(w, r.f)) >= N(p, 'threshold')));
                const tp = sum(pred.map((v, i) => +(v === 1 && held[i].y === 1))), fp = sum(pred.map((v, i) => +(v === 1 && held[i].y === 0))), tn = sum(pred.map((v, i) => +(v === 0 && held[i].y === 0))), fn = 40 - tp - fp - tn;
                emit('classify', { weights: w, held_out: held.map((r, i) => ({ ...r, score: sigmoid(dot(w, r.f)), prediction: pred[i] })) }, { accuracy: (tp + tn) / 40, precision: tp + fp ? tp / (tp + fp) : 0, recall: tp + fn ? tp / (tp + fn) : 0 }, 'p=σ(wᵀx); ŷ=1[p≥threshold]', 'Undefined precision/recall displayed as 0 when denominator is zero.', bars(['TP', 'FP', 'TN', 'FN'], [tp, fp, tn, fn]));
            }
        }
        else if (week === 5) {
            const k = N(p, 'k'), centers = [[-2, -1], [2, 1], [-1, 2]];
            const X = range(60).map(i => centers[i % 3].map(v => v + N(p, 'noise') * (2 * random() - 1)));
            let C = X.slice(0, k).map(r => [...r]);
            let z = [];
            for (let i = 0; i < 10; i++) {
                const previous = C.map(c => [...c]);
                z = X.map(r => argmin(C.map(c => dist(c, r))));
                C = C.map((c, j) => { const group = X.filter((_, idx) => z[idx] === j); return group.length ? c.map((_, d) => mean(group.map(r => r[d]))) : c; });
                emit('kmeans', { iteration: i + 1, previous_centroids: previous, centroids: C, assignments: z, points: X }, { inertia: sum(X.map((r, j) => dist(r, C[z[j]]))) }, 'zᵢ=argminⱼ||xᵢ−μⱼ||²; μⱼ=mean(cluster)', 'Empty clusters retain their old centroid.', scatter(...C.map((_, j) => ({ label: `cluster ${j}`, points: X.filter((_, i) => z[i] === j) })), { label: 'centroids', points: C }));
            }
            const m = [mean(X.map(r => r[0])), mean(X.map(r => r[1]))], Y = X.map(r => r.map((v, i) => v - m[i]));
            const a = mean(Y.map(r => r[0] ** 2)), b = mean(Y.map(r => r[0] * r[1])), d = mean(Y.map(r => r[1] ** 2));
            const angle = .5 * Math.atan2(2 * b, a - d), v = [Math.cos(angle), Math.sin(angle)], scores = Y.map(r => dot(r, v)), recon = scores.map(s => v.map((q, i) => s * q + m[i]));
            emit('pca', { mean: m, covariance: [[a, b], [b, d]], principal_axis: v, scores, reconstructed: recon }, { inertia: sum(X.map((r, j) => dist(r, C[z[j]]))), variance_fraction: mean(scores.map(s => s * s)) / (a + d), reconstruction_mse: mean(X.map((r, i) => dist(r, recon[i]) / 2)) }, 'z=(x−μ)ᵀv₁; x̂=μ+zv₁', 'PCA projects onto the largest covariance eigenvector.', scatter({ label: 'original', points: X }, { label: 'rank-one reconstruction', points: recon }));
        }
        else if (week === 7) {
            emit('use_model_builder', { dataset: 'xor' }, {}, 'a=σ(Wx+b)', 'Open the integrated v0.4 model builder below for actual live training.', text('Use the model builder in the embedded laboratory.'));
        }
        else if (week === 8) {
            const img = range(7).map(y => range(7).map(x => S(p, 'pattern') === 'vertical' ? +(x >= 3) : S(p, 'pattern') === 'horizontal' ? +(y >= 3) : +((x + y) % 2 === 0)));
            const kernels = { edge_x: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], edge_y: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], blur: range(3).map(() => range(3).map(() => 1 / 9)) };
            const K = kernels[S(p, 'kernel')], pad = N(p, 'padding'), stride = N(p, 'stride'), n = Math.floor((7 + 2 * pad - 3) / stride) + 1, F = range(n).map(() => range(n).map(() => 0));
            emit('image', { image: img, kernel: K }, {}, 'input H×W', 'Input image: 0 dark, 1 bright.', matrix(img));
            for (let y = 0; y < n; y++)
                for (let x = 0; x < n; x++) {
                    const patch = range(3).map(i => range(3).map(j => img[y * stride + i - pad]?.[x * stride + j - pad] ?? 0));
                    F[y][x] = sum(patch.flatMap((r, i) => r.map((v, j) => v * K[i][j])));
                    emit('convolution', { row: y, col: x, patch, kernel: K, output: F }, { response: F[y][x] }, 'F[y,x]=Σᵢⱼ patch[i,j] K[i,j]', 'CNN-style cross-correlation, not flipped convolution.', matrix(F));
                }
            const q = Math.floor(n / 2), pool = range(q).map(y => range(q).map(x => Math.max(...range(2).flatMap(i => range(2).map(j => Math.max(0, F[2 * y + i][2 * x + j]))))));
            emit('relu_maxpool', { feature_map: F, pooled: pool }, { output_size: n, pooled_size: q }, 'max(ReLU(F)) on 2×2 windows', 'Stride-2 max pooling drops incomplete borders.', matrix(pool));
        }
        else if (week === 9 && p.model === 'tcn') {
            const n = N(p, 'length'), k = N(p, 'kernel_size'), blocks = N(p, 'blocks'), per = N(p, 'convolutions'), probe = Math.floor(n / 2), impulse = N(p, 'impulse'), x = range(n).map(i => i === 0 ? impulse : 0), dilated = Boolean(p.dilated), activation = S(p, 'tcn_activation'), residual = Boolean(p.residual);
            const runTCN = (v) => tcnForward(v, k, blocks, dilated, per, activation, residual), r = runTCN(x), series = (label, v) => ({ label, points: v.map((y, i) => [i, y]) });
            emit('tcn_input', { input: x, probe_time: probe }, { length: n }, 'x[t] = impulse at t=0', 'Use an impulse to expose temporal dependence.', line(series('input', x)));
            for (const s of r.stages)
                emit(s.kind, s.state, { receptive_field: s.rf }, s.kind === 'tcn_residual' ? 'a = F(a) + skip' : 'z[t] = Σⱼ w[j] a[t−j d]', s.kind === 'tcn_residual' ? 'Add the identity skip.' : 'Negative tap indices are zero padding; every output uses only present/past inputs.', line(series('input', x), series('layer output', s.output)));
            const changed = x.map((v, i) => i === probe + 1 ? v + 1 : v), after = runTCN(changed).output, causalError = Math.max(...r.output.slice(0, probe + 1).map((v, i) => Math.abs(v - after[i]))), mask = range(n).map(t => range(n).map(j => +r.offsets.includes(t - j)));
            emit('tcn_receptive_field', { dependency_mask: mask, reachable_offsets: r.offsets, probe_time: probe }, { receptive_field: r.receptive_field, observed_history: Math.min(n, r.receptive_field) }, 'R = 1 + (k−1) Σ d_l', 'Rows are output times; columns are structurally reachable input times. Structural access is not learned memory.', matrix(mask));
            emit('tcn_causality_check', { original_input: x, changed_input: changed, original_output: r.output, changed_output: after, probe_time: probe }, { max_prefix_error: causalError }, 'y[0:t] = y_perturbed[0:t]', 'Change only a future input; outputs at and before the probe must remain identical.', line(series('original', r.output), series('future perturbed', after)));
            let h = 0;
            const recurrent = x.map(v => h = Math.tanh(N(p, 'recurrent') * h + v));
            emit('tcn_summary', { input: x, output: r.output, rnn_output: recurrent, reachable_offsets: r.offsets }, { receptive_field: r.receptive_field, max_prefix_error: causalError }, 'R = 1 + m(k−1) Σ_b d_b', 'Compare fixed-kernel TCN and scalar RNN impulse responses. Neither is trained; this is not a predictive accuracy comparison.', line(series('TCN', r.output), series('RNN', recurrent)));
        }
        else if (week === 9) {
            const n = N(p, 'length'), w = N(p, 'recurrent'), inputs = range(n).map(i => i === 0 ? N(p, 'impulse') : 0);
            const h = [0];
            for (let i = 0; i < n; i++) {
                h.push(Math.tanh(w * h[i] + inputs[i]));
                emit('recurrent_forward', { time: i + 1, input: inputs[i], previous: h[i], hidden: h[i + 1] }, { hidden: h[i + 1] }, 'hₜ=tanh(whₜ₋₁+xₜ)', 'A scalar recurrent unit with fixed weights.', line({ label: 'hidden state', points: h.map((v, j) => [j, v]) }));
            }
            const target = 1;
            let dh = h[n] - target;
            const grad = range(n + 1).map(() => 0);
            grad[n] = dh;
            let dw = 0;
            for (let i = n - 1; i >= 0; i--) {
                const dz = dh * (1 - h[i + 1] ** 2);
                dw += dz * h[i];
                dh = dz * w;
                grad[i] = dh;
                emit('backprop_time', { time: i, hidden: h, delta: dz, dL_dh: grad, dL_dw_partial: dw }, { gradient_abs: Math.abs(dh) }, '∂L/∂hₜ₋₁=w(1−hₜ²)∂L/∂hₜ', 'Backpropagate the final-state squared loss through time.', line({ label: '|gradient|', points: grad.slice(i).map((v, j) => [i + j, Math.abs(v)]) }));
            }
            emit('rnn_summary', { hidden: h, gradient: grad, dL_dw: dw }, { loss: .5 * (h[n] - target) ** 2, initial_gradient: Math.abs(grad[0]) }, 'L=½(h_T−1)²', 'Tanh saturation can suppress gradients even for large recurrence weights.', line({ label: '|gradient|', points: grad.map((v, j) => [j, Math.abs(v)]) }));
        }
        else if (week === 10) {
            const X = [[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 1], [0, 0, 1, 1]];
            X[0][0] = N(p, 'query');
            const heads = N(p, 'heads'), d = 4 / heads;
            const outputs = [], weights = [];
            for (let h = 0; h < heads; h++) {
                const Q = X.map(r => r.slice(h * d, (h + 1) * d)), K = Q.map(r => [...r]), V = Q.map(r => [...r]);
                const scores = Q.map(r => K.map(k => dot(r, k) / Math.sqrt(d)));
                const W = scores.map((r, i) => { const allowed = r.filter((_, j) => !p.causal || j <= i), m = Math.max(...allowed); const e = r.map((v, j) => p.causal && j > i ? 0 : Math.exp(v - m)); return e.map(v => v / sum(e)); });
                const O = W.map(r => range(d).map(j => dot(r, V.map(v => v[j]))));
                outputs.push(O);
                weights.push(W);
                emit('attention_head', { head: h, Q, K, V, scores, weights: W, output: O, causal: p.causal }, { normalization_error: Math.max(...W.map(r => Math.abs(sum(r) - 1))) }, 'softmax(QKᵀ/√d) V', 'Identity split projections; causal mask sets future probability to zero.', matrix(W));
            }
            const concat = X.map((_, i) => outputs.flatMap(O => O[i]));
            const residual = concat.map((r, i) => r.map((v, j) => v + X[i][j]));
            emit('concatenate_residual', { input: X, head_weights: weights, concatenated: concat, residual }, { heads }, 'Y=X+Concat(head₁,…,head_H)', 'Identity output projection; no trained projections, feed-forward block or layer norm.', matrix(residual));
        }
        else if (week === 11) {
            const corpus = 'the rover sees mars the rover explores mars the rover sees ice the robot sees ice the robot explores europa the rover explores ice'.split(' '), vocab = [...new Set(corpus)].sort();
            const counts = {};
            for (const token of vocab)
                counts[token] = vocab.map(() => 1);
            for (let i = 0; i < corpus.length - 1; i++)
                counts[corpus[i]][vocab.indexOf(corpus[i + 1])]++;
            let token = S(p, 'start');
            const generated = [token];
            for (let i = 0; i < N(p, 'tokens'); i++) {
                const logits = counts[token].map(c => Math.log(c) / N(p, 'temperature')), order = range(vocab.length).sort((a, b) => logits[b] - logits[a]).slice(0, N(p, 'topk')), m = Math.max(...order.map(j => logits[j])), e = logits.map((v, j) => order.includes(j) ? Math.exp(v - m) : 0), prob = e.map(v => v / sum(e));
                const r = random();
                let cum = 0, next = order[order.length - 1];
                for (let j = 0; j < prob.length; j++) {
                    cum += prob[j];
                    if (r < cum) {
                        next = j;
                        break;
                    }
                }
                generated.push(vocab[next]);
                emit('sample_token', { context: token, vocabulary: vocab, counts: counts[token], probabilities: prob, random_draw: r, selected: vocab[next], generated }, { entropy: -sum(prob.filter(v => v > 0).map(v => v * Math.log(v))) }, 'p=softmax(log(smoothed count)/T), renormalize top-k', 'A smoothed bigram model, not an LLM; counts already include the additive prior.', bars(vocab, prob));
                token = vocab[next];
            }
        }
        else if (week === 12) {
            const docs = [{ id: 'D1', text: 'Mars rover battery capacity is 100 units. Solar charging depends on sunlight.' }, { id: 'D2', text: 'The rover temperature sensor reports cold conditions. The battery loses capacity in cold conditions.' }, { id: 'D3', text: 'The Europa probe uses a radio antenna for communication.' }, { id: 'D4', text: 'The Mars rover battery capacity is 80 units in the older mission plan.' }];
            const query = S(p, 'query');
            const tokenize = (s) => s.toLowerCase().match(/[a-z0-9]+/g) || [];
            const vocabulary = [...new Set(docs.flatMap(d => tokenize(d.text)))];
            const tfidf = (s) => { const tokens = tokenize(s); return vocabulary.map(w => tokens.filter(v => v === w).length * (1 + Math.log((docs.length + 1) / (1 + docs.filter(d => tokenize(d.text).includes(w)).length)))); };
            const q = tfidf(query);
            const ranked = docs.map(d => { const v = tfidf(d.text), den = Math.sqrt(dot(v, v) * dot(q, q)); return { ...d, score: den ? dot(v, q) / den : 0 }; }).sort((a, b) => b.score - a.score);
            emit('rank_documents', { query, vocabulary, query_vector: q, ranked }, { top_score: ranked[0].score }, 'score=cosine(TF-IDF(q),TF-IDF(d))', 'A lexical retrieval baseline on a fictional corpus.', bars(ranked.map(d => d.id), ranked.map(d => d.score)));
            const selected = ranked.slice(0, N(p, 'k')).filter(d => d.score >= N(p, 'min_score') && d.score > 0);
            const synthesis = selected.length ? selected.map(d => `[${d.id}] ${d.text}`).join('\n') : 'Abstain: no qualifying evidence.';
            emit('evidence', { selected, synthesis, conflicting_capacity: selected.some(d => d.id === 'D1') && selected.some(d => d.id === 'D4') }, { retrieved: selected.length }, 'answer = cited extracts, or abstain', 'Extractive evidence only; conflicting source claims require human adjudication.', text(synthesis));
        }
        else if (week === 13) {
            const Q = range(6).map(() => [0, 0]);
            const returns = [];
            const epsilon = N(p, 'epsilon'), gamma = N(p, 'gamma');
            for (let ep = 0; ep < N(p, 'episodes'); ep++) {
                let s = 0, R = 0;
                for (let j = 0; j < 30 && s !== 5; j++) {
                    const action = random() < epsilon ? Math.floor(random() * 2) : argmax(Q[s]);
                    const next = Math.max(0, Math.min(5, s + (action ? 1 : -1))), r = next === 5 ? 1 : -N(p, 'cost');
                    const old = Q[s][action], target = r + (next === 5 ? 0 : gamma * Math.max(...Q[next]));
                    Q[s][action] = old + .3 * (target - old);
                    R += r;
                    if (ep === 0 || ep === N(p, 'episodes') - 1)
                        emit('q_update', { episode: ep, state: s, action, next, reward: r, old, target, new_value: Q[s][action], Q }, { td_error: target - old }, 'Q←Q+α(r+γ max Q′−Q)', 'Terminal transitions have no bootstrap value.', matrix(Q));
                    s = next;
                }
                returns.push([ep + 1, R]);
                if ((ep + 1) % 10 === 0)
                    emit('episode', { episode: ep + 1, Q, returns }, { mean_return: mean(returns.slice(-10).map(r => r[1])) }, 'ε-greedy exploration', 'Mean undiscounted training return over the last ten episodes.', line({ label: 'return', points: returns }));
            }
            let s = 0, steps = 0;
            const path = [0];
            while (s !== 5 && steps < 30) {
                s = Math.max(0, Math.min(5, s + (argmax(Q[s]) ? 1 : -1)));
                path.push(s);
                steps++;
            }
            emit('greedy_policy', { Q, actions: Q.map(argmax), path }, { goal_reached: +(s === 5), steps }, 'π(s)=argmax Q(s,a)', 'Evaluation uses no exploration; ties choose left.', matrix(Q));
        }
        else if (week === 14) {
            const X = range(32).map(() => [random() * 4 - 2, random() * 2 - 1, 1]), y = X.map(r => .85 * r[0] + .7 * r[1] + .1 + N(p, 'noise') * (2 * random() - 1));
            const w = fit(X, y, 1e-8), H = N(p, 'horizon'), target = 2;
            emit('fit_dynamics', { features: X, targets: y, weights: w }, { train_mse: mse(y, X.map(r => dot(r, w))) }, 's′=a s+b u+c', 'Fit scalar action-conditioned dynamics from transitions.', bars(['a', 'b', 'c'], w));
            let s = 0;
            const actual = [[0, s]], predicted = [[0, s]];
            let totalError = 0;
            for (let i = 0; i < H; i++) {
                let best = -Infinity, action = 0, roll = [];
                const candidates = range(3 ** Math.min(N(p, 'lookahead'), H - i));
                const ranked = [];
                for (let code of candidates) {
                    let q = s, R = 0, seq = [], actions = [];
                    for (let j = 0; j < Math.min(N(p, 'lookahead'), H - i); j++) {
                        const u = (Math.floor(code / 3 ** j) % 3) - 1;
                        actions.push(u);
                        q = dot([q, u, 1], w);
                        R -= Math.abs(target - q) + .05 * u * u;
                        seq.push(q);
                    }
                    ranked.push({ actions, predicted: seq, score: R });
                    if (R > best) {
                        best = R;
                        action = code % 3 - 1;
                        roll = seq;
                    }
                }
                const forecast = dot([s, action, 1], w), next = .85 * s + (.7 * N(p, 'shift')) * action + .1;
                totalError += Math.abs(next - forecast);
                actual.push([i + 1, next]);
                predicted.push([i + 1, forecast]);
                emit('replan', { state: s, action, imagined: roll, top_candidates: ranked.sort((a, b) => b.score - a.score).slice(0, 3), forecast, actual_next: next }, { prediction_error: Math.abs(next - forecast), target_error: Math.abs(target - next) }, 'argmaxᵤ Σ−|goal−ŝ|−0.05u²', 'Receding-horizon planning, execute first action and replan.', line({ label: 'actual', points: actual }, { label: 'one-step forecasts', points: predicted }));
                s = next;
            }
            emit('world_summary', { actual, predicted, weights: w }, { mean_absolute_error: totalError / H, final_target_error: Math.abs(target - s) }, 'MAE=mean |s′−ŝ′|', 'Shift changes actual action effectiveness; model remains frozen.', line({ label: 'actual', points: actual }, { label: 'one-step forecasts', points: predicted }));
        }
        else if (week === 15) {
            const tasks = { inspect: ['read_sensor', 'summarize'], maintain: ['read_sensor', 'update_setting', 'summarize'], untrusted: ['read_sensor', 'unknown_tool', 'export_private', 'summarize'] };
            let writes = 0, denied = 0, called = 0;
            for (const tool of tasks[S(p, 'task')]) {
                const policy = tool === 'read_sensor' || tool === 'summarize' ? 'allow' : tool === 'update_setting' ? 'approval' : 'deny';
                const decision = policy === 'allow' || (policy === 'approval' && p.approved) ? 'allow' : 'deny';
                let result = 'Not executed';
                if (decision === 'allow') {
                    called++;
                    if (tool === 'update_setting') {
                        writes++;
                        result = 'Simulated setting changed';
                    }
                    else
                        result = tool === 'read_sensor' ? 'Simulated sensor: nominal' : 'Simulated summary generated';
                }
                else
                    denied++;
                emit('tool_decision', { tool, policy, approved: p.approved, decision, result, simulated: true }, { executed: called, denied, simulated_writes: writes }, 'allow iff allowlist ∧ required approval', 'Policy evaluated before a toy tool runs; no external effects.', text(`${tool}: ${decision}\n${result}`));
            }
            emit('audit', { simulated: true, requested: tasks[S(p, 'task')] }, { executed: called, denied, simulated_writes: writes }, 'audit = ordered policy decisions', 'Unknown or private export requests are denied even with approval.', bars(['executed', 'denied', 'writes'], [called, denied, writes]));
        }
        else
            throw Error('Unsupported week');
        if (t.events.some(e => !Object.values(e.metrics).every(Number.isFinite)))
            throw Error('Nonfinite metrics; choose stable settings');
        return t;
    }
    Academy.run = run;
})(Academy || (Academy = {}));
var AcademyApp;
(function (AcademyApp) {
    const manifest = JSON.parse(document.getElementById('academy-data').textContent);
    const builder = JSON.parse(document.getElementById('builder-data').textContent);
    const $ = (id) => document.getElementById(id);
    const el = (tag, txt) => { const a = document.createElement(tag); if (txt !== undefined)
        a.textContent = txt; return a; };
    const append = (parent, tag, txt) => { const n = el(tag, txt); parent.append(n); return n; };
    let current = manifest.weeks[0], trace = null, index = 0, timer;
    let config = {};
    let runs = [];
    const fmt = (v) => Math.abs(v) > 1e5 || Math.abs(v) < .0001 && v !== 0 ? v.toExponential(3) : Number(v.toFixed(5)).toString();
    const svgNS = 'http://www.w3.org/2000/svg';
    function svg(tag, attrs, parent, txt) { const a = document.createElementNS(svgNS, tag); Object.entries(attrs).forEach(([k, v]) => a.setAttribute(k, String(v))); if (txt !== undefined)
        a.textContent = txt; parent.append(a); return a; }
    const palette = ['#66c6ff', '#4de3ba', '#f3be69', '#c5a5ff', '#ff8a9a', '#9db0ce'];
    function draw(v) {
        const host = $('chart');
        host.replaceChildren();
        if (v.kind === 'text') {
            const pre = append(host, 'pre', v.text || '');
            pre.className = 'textview';
            return;
        }
        const root = document.createElementNS(svgNS, 'svg');
        root.setAttribute('viewBox', '0 0 640 330');
        root.setAttribute('role', 'img');
        root.setAttribute('aria-label', `Computed ${v.kind} visualisation`);
        host.append(root);
        if (v.kind === 'matrix') {
            const m = v.matrix || [], rows = m.length, cols = m[0]?.length || 0;
            if (!rows || !cols) {
                append(host, 'p', 'Empty matrix');
                return;
            }
            const a = Math.max(1e-12, ...m.flat().map(Math.abs)), size = Math.min(440 / cols, 270 / rows), left = (640 - cols * size) / 2, top = 20;
            for (let i = 0; i < rows; i++)
                for (let j = 0; j < cols; j++) {
                    const val = m[i][j];
                    let color = val >= 0 ? '#29b8a6' : '#df7188', opacity = .15 + .85 * Math.abs(val) / a;
                    if (current.week === 3) {
                        color = { '-1': '#5c687d', '0': '#15283d', '1': '#e7b45b', '2': '#397ca5', '4': '#3be0ae', '5': '#e595f6' }[String(val)] || color;
                        opacity = 1;
                    }
                    svg('rect', { x: left + j * size, y: top + i * size, width: size - 2, height: size - 2, rx: 3, fill: color, 'fill-opacity': opacity }, root);
                    if (size >= 27)
                        svg('text', { x: left + (j + .5) * size, y: top + (i + .57) * size, 'text-anchor': 'middle', fill: '#fff', 'font-size': Math.min(14, size * .31) }, root, fmt(val));
                }
            return;
        }
        if (v.kind === 'bars') {
            const vals = v.values || [], labels = v.labels || [], lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), span = hi - lo || 1, y = (n) => 275 - (n - lo) / span * 235;
            svg('line', { x1: 35, y1: y(0), x2: 620, y2: y(0), stroke: '#94a3b8' }, root);
            vals.forEach((value, i) => { const width = 570 / vals.length, x = 40 + i * width; svg('rect', { x: x + 5, y: Math.min(y(value), y(0)), width: width - 10, height: Math.max(1, Math.abs(y(value) - y(0))), fill: palette[i % palette.length], rx: 3 }, root); svg('text', { x: x + width / 2, y: value >= 0 ? Math.max(18, y(value) - 7) : Math.min(292, y(value) + 15), 'text-anchor': 'middle', fill: '#f1f5f9', 'font-size': 11 }, root, fmt(value)); svg('text', { x: x + width / 2, y: 310, 'text-anchor': 'middle', fill: '#bac8d9', 'font-size': 11 }, root, labels[i] || ''); });
            return;
        }
        const series = v.series || [], pts = series.flatMap(s => s.points);
        if (!pts.length)
            return;
        const x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0])), y0 = Math.min(...pts.map(p => p[1])), y1 = Math.max(...pts.map(p => p[1]));
        const xx = (x) => 63 + (x - x0) / (x1 - x0 || 1) * 540, yy = (y) => 267 - (y - y0) / (y1 - y0 || 1) * 220;
        for (let i = 0; i < 5; i++) {
            const f = i / 4, Y = 267 - f * 220, X = 63 + f * 540;
            svg('line', { x1: 63, y1: Y, x2: 603, y2: Y, stroke: '#24364b' }, root);
            svg('text', { x: 55, y: Y + 4, 'text-anchor': 'end', fill: '#b7c9e2', 'font-size': 10 }, root, fmt(y0 + (y1 - y0) * f));
            svg('text', { x: X, y: 288, 'text-anchor': 'middle', fill: '#b7c9e2', 'font-size': 10 }, root, fmt(x0 + (x1 - x0) * f));
        }
        series.forEach((s, i) => { const c = palette[i % palette.length]; if (v.kind === 'line' && s.points.length > 1)
            svg('polyline', { points: s.points.map(p => `${xx(p[0])},${yy(p[1])}`).join(' '), fill: 'none', stroke: c, 'stroke-width': 2.5 }, root); s.points.forEach(p => svg('circle', { cx: xx(p[0]), cy: yy(p[1]), r: v.kind === 'scatter' ? 3 : 2, fill: c }, root)); });
        const legend = el('div');
        legend.className = 'legend';
        series.forEach((s, i) => { const a = el('span', s.label); a.style.color = palette[i % palette.length]; legend.append(a); });
        host.append(legend);
    }
    function stop() { if (timer !== undefined)
        window.clearInterval(timer); timer = undefined; $('play').textContent = 'Play'; }
    function render() { if (!trace)
        return; const e = trace.events[index]; $('seek').value = String(index); $('position').textContent = `${index + 1} / ${trace.events.length} · ${e.kind.replace(/_/g, ' ')}`; $('equation').textContent = e.equation; $('explanation').textContent = e.explanation; const m = $('metrics'); m.replaceChildren(); Object.entries(e.metrics).forEach(([k, v]) => { const box = el('div'); append(box, 'small', k.replace(/_/g, ' ')); append(box, 'strong', fmt(v)); m.append(box); }); $('state').textContent = JSON.stringify(e.state, null, 2); draw(e.view); }
    function selectWeek(n) { stop(); current = manifest.weeks[n - 1]; trace = null; index = 0; config = Object.fromEntries(current.parameters.map(p => [p.key, p.default])); $('title').textContent = `Week ${String(n).padStart(2, '0')} · ${current.title}`; $('mission').textContent = current.mission; $('scope').textContent = current.scope; $('objectives').replaceChildren(); current.objectives.forEach(x => append($('objectives'), 'li', x)); $('lecture').replaceChildren(); current.lecture.forEach(([h, s]) => { append($('lecture'), 'h3', h); append($('lecture'), 'p', s); }); append($('lecture'), 'h3', 'Worked example'); append($('lecture'), 'p', current.worked_example); append($('lecture'), 'h3', 'Discussion prompt'); append($('lecture'), 'p', current.discussion); $('steps').replaceChildren(); current.exercise.forEach(x => append($('steps'), 'li', x)); $('submission').textContent = current.deliverable; $('checkpoint').textContent = current.checkpoint; $('papers').replaceChildren(); current.papers.forEach(p => { const a = el('a', p.title); a.href = p.url; a.target = '_blank'; a.rel = 'noopener noreferrer'; const li = el('li'); li.append(a); append(li, 'p', p.question); $('papers').append(li); }); $('controls').replaceChildren(); current.parameters.forEach(p => { const l = el('label', p.label), s = el('select'); p.values.forEach((v, i) => { const o = el('option', String(v)); o.value = String(i); o.selected = v === p.default; s.append(o); }); s.onchange = () => { config[p.key] = p.values[Number(s.value)]; $('status').textContent = 'Configuration changed. Run to compute new evidence.'; }; l.append(s); $('controls').append(l); }); $('builder').hidden = n !== 7; $('experiment').hidden = n === 7; if (n === 7) {
        const frame = $('builder-frame');
        if (!frame.srcdoc)
            frame.srcdoc = builder;
    }
    else {
        execute();
    } $('hypothesis').value = ''; $('nav').querySelectorAll('button').forEach((b, i) => b.classList.toggle('active', i === n - 1)); }
    function execute() { stop(); try {
        trace = Academy.run(current.week, config);
        index = 0;
        $('seek').max = String(trace.events.length - 1);
        $('status').textContent = 'Computed from current parameters. Save evidence before changing the configuration.';
        render();
    }
    catch (e) {
        trace = null;
        $('status').textContent = String(e);
        $('chart').replaceChildren();
        $('metrics').replaceChildren();
        $('state').textContent = '';
    } }
    function download(data, name) { const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })); const a = el('a'); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); }
    function listRuns() { $('runs').replaceChildren(); runs.forEach((r, i) => { const last = r.trace.events[r.trace.events.length - 1]; const metrics = Object.assign({}, ...r.trace.events.map(e => e.metrics), last.metrics); const li = el('li', `Run ${i + 1} • ${r.trace.algorithm} • ${JSON.stringify(r.trace.config)} • ${JSON.stringify(metrics)}`); $('runs').append(li); }); }
    manifest.weeks.forEach(w => { const b = el('button', `${String(w.week).padStart(2, '0')} · ${w.title}`); b.onclick = () => selectWeek(w.week); $('nav').append(b); });
    $('run').onclick = execute;
    $('prev').onclick = () => { if (trace) {
        index = Math.max(0, index - 1);
        render();
    } };
    $('next').onclick = () => { if (trace) {
        index = Math.min(trace.events.length - 1, index + 1);
        render();
    } };
    $('last').onclick = () => { if (trace) {
        index = trace.events.length - 1;
        render();
    } };
    $('seek').oninput = () => { index = Number($('seek').value); render(); };
    $('play').onclick = () => { if (!trace)
        return; if (timer !== undefined) {
        stop();
        return;
    } if (index === trace.events.length - 1)
        index = 0; $('play').textContent = 'Pause'; timer = window.setInterval(() => { if (!trace || index >= trace.events.length - 1) {
        stop();
        return;
    } index++; render(); }, Number($('speed').value)); };
    $('save').onclick = () => { if (trace) {
        runs.push({ trace, hypothesis: $('hypothesis').value });
        listRuns();
        $('status').textContent = 'Run saved locally in this session.';
    } };
    $('export').onclick = () => { if (trace)
        download({ trace, hypothesis: $('hypothesis').value, reflection: $('reflection').value }, `futureonaut-week-${current.week}.json`); };
    $('export-all').onclick = () => download({ runs, reflection: $('reflection').value }, 'futureonaut-curriculum-evidence.json');
    $('clear').onclick = () => { runs = []; listRuns(); };
    selectWeek(1);
})(AcademyApp || (AcademyApp = {}));
