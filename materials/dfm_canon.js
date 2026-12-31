/* The same canon from the browser engine: node materials/dfm_canon.js > canon-node.json */
const r = require("../assets/dfm-live.js");
const K = [0, 1, 2, 3], S5 = [1, 2, 3, 4, 5], out = {};
const pick = (m) => ({ label: m.label, on: m.on, dist: m.dist, cover: m.cover });
out.ab = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100].map((t) => r.AB[t]);
out.real = K.map((k) => r.avg(S5.map((s) => pick(r.measure(r.draw(k, 400, s), k)))));
out.judge = []; for (let t = 0; t <= 100; t += 10) out.judge.push(r.judge(t));
out.guess = K.map((k) => [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100].map((t) => { const g = r.guess(k, t); return { loss: g.loss, floor: g.floor, miss: g.miss, size: g.size, first: [0, 1, 2].map((i) => [g.guess[2 * i], g.guess[2 * i + 1]]) }; }));
out.scale = K.map((label) => [0, 1, 2, 3, 4, 6, 8, 12].map((scale) => r.five({ label, scale })));
const ns = [2, 3, 5, 10, 20, 50, 100];
out.steps = {}; for (const f of ["plain", "fresh"]) out.steps[f] = K.map((label) => ns.map((steps) => r.five({ label, steps, fresh: f === "fresh" })));
out.same_start = {};
for (const f of ["plain", "fresh"]) { const e = {}; for (const n of [5, 10, 20, 50, 100]) e[n] = r.make({ steps: n, fresh: f === "fresh" }); out.same_start[f] = [5, 10, 20, 50].map((n) => r.gap(e[n], e[100])); }
out.two_seeds = r.gap(r.make({ steps: 100 }), r.make({ steps: 100, seed: 2 }));
out.middle = {}; for (const [lo, hi] of [[20, 50], [0, 50], [20, 100], [51, 100], [0, 19]]) out.middle[lo + "-" + hi] = K.map((label) => r.five({ label, scale: 8, lo, hi }));
out.single = []; for (const scale of [1, 6]) for (const fresh of [false, true]) { const x = r.make({ label: 3, scale, fresh }); out.single.push([0, 1, 2, 3, 4, 5].map((i) => [x[2 * i], x[2 * i + 1]])); }
const R = r.rng(77), pics = []; for (let i = 0; i < 200; i++) { const cx = -.35 + .7 * R(), cy = -.35 + .7 * R(); pics.push(r.raster(i % 4, cx, cy, .7 + .35 * R())); }
const ks = [2, 4, 8, 16, 32, 64], e = (x, k) => r.rms(x, r.squeeze(x, k).back);
out.squeeze = { test: ks.map((k) => pics.reduce((a, p) => a + e(p, k), 0) / 200), bars: ks.map((k) => e(r.bars(), k)), tiny: ks.map((k) => e(r.raster(0, .5, .5, .3), k)), shapes: K.map((j) => ks.map((k) => e(r.raster(j, 0, 0, .9), k))) };
out.copy = {}; for (const n of [5, 20, 100, 400]) { const p = r.copies(n, "perfect"); out.copy[n] = { perfect: p.near, chance: p.chance, main: r.copies(n, "main").near }; }
out.copy.net20 = r.copies(20, "copy").near;
out.frames = {}; for (const m of ["fresh", "same", "turn"]) out.frames[m] = r.jump(r.frames(m));
console.log(JSON.stringify(out));
