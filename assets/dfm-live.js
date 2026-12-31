/* dfm-live.js - the diffusion engine behind the pages, by Phoebe Fu.
   Plain JavaScript, offline. A small network trained beforehand runs here for real: nothing is played back.
   Part 1 is the maths (also runs in node). Part 2 draws the widgets. */
(function (root) {
  "use strict";
  var inNode = typeof module !== "undefined" && module.exports;
  var W = inNode ? require("./dfm-weights.js") : root.DFM_WEIGHTS;
  var SQ = inNode ? require("./dfm-squeeze.js") : root.DFM_SQUEEZE;

  /* ================= PART 1: THE MATHS ================= */

  var T = 100, PIECES = 40, TOL = 0.1, MIN_DOTS = 3, HIDDEN = 64;
  var NAMES = ["ring", "square", "triangle", "wave"];

  /* mulberry32: a small seeded generator, so the same seed always gives the same noise */
  function rng(a) {
    a = a >>> 0;
    var f = function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    f.normal = function () { var u = 1 - f(), v = f(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    return f;
  }
  /* n dots of pure noise, stored x, y, x, y ... */
  function noise(seed, n) { var r = rng(seed), o = new Float64Array(2 * n); for (var i = 0; i < 2 * n; i++) o[i] = r.normal(); return o; }

  /* ---------- the four outlines ---------- */
  function poly(k) {
    var p = [], i, a;
    if (k === 0) for (i = 0; i <= 240; i++) { a = 2 * Math.PI * i / 240; p.push([1.2 * Math.cos(a), 1.2 * Math.sin(a)]); }
    else if (k === 1) p = [[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]];
    else if (k === 2) for (i = 0; i < 4; i++) { a = Math.PI * (0.5 + 2 * i / 3); p.push([1.45 * Math.cos(a), 1.45 * Math.sin(a) - 0.2]); }
    else for (i = 0; i <= 240; i++) p.push([-1.7 + 3.4 * i / 240, 0.7 * Math.sin(2 * Math.PI * i / 240 * 1.5)]);
    return p;
  }
  var POLY = [0, 1, 2, 3].map(poly);
  var SEG = POLY.map(function (p) {
    var s = [], c = 0;
    for (var i = 0; i + 1 < p.length; i++) {
      var dx = p[i + 1][0] - p[i][0], dy = p[i + 1][1] - p[i][1], L = Math.sqrt(dx * dx + dy * dy);
      s.push({ x: p[i][0], y: p[i][1], dx: dx, dy: dy, L: L, from: c }); c += L;
    }
    s.total = c; return s;
  });
  /* distance from a dot to outline k, and where along the outline it lands (0 to 1) */
  function locate(x, y, k) {
    var s = SEG[k], best = 1e9, pos = 0;
    for (var i = 0; i < s.length; i++) {
      var g = s[i], f = ((x - g.x) * g.dx + (y - g.y) * g.dy) / (g.L * g.L);
      f = f < 0 ? 0 : f > 1 ? 1 : f;
      var u = x - g.x - f * g.dx, v = y - g.y - f * g.dy, d = u * u + v * v;
      if (d < best) { best = d; pos = (g.from + f * g.L) / s.total; }
    }
    return [Math.sqrt(best), pos];
  }
  function at(k, u) { /* the dot a share u of the way along outline k */
    var s = SEG[k], z = u * s.total, i = 0;
    while (i + 1 < s.length && s[i + 1].from <= z) i++;
    var f = (z - s[i].from) / s[i].L;
    return [s[i].x + f * s[i].dx, s[i].y + f * s[i].dy];
  }
  function draw(k, n, seed) { /* n clean training dots of shape k, with a little hand wobble */
    var r = rng(seed), o = new Float64Array(2 * n);
    for (var i = 0; i < n; i++) { var p = at(k, r()); o[2 * i] = p[0] + 0.02 * r.normal(); o[2 * i + 1] = p[1] + 0.02 * r.normal(); }
    return o;
  }

  /* four measurements of a finished cloud */
  function measure(x, k) {
    var n = x.length / 2, lab = 0, on = 0, dist = 0, hits = [], i, m;
    for (i = 0; i < PIECES; i++) hits.push(0);
    for (i = 0; i < n; i++) {
      var q = locate(x[2 * i], x[2 * i + 1], k), mine = true;
      for (m = 0; m < 4 && mine; m++) if (m !== k) { var d = locate(x[2 * i], x[2 * i + 1], m)[0]; if (d < q[0] || (d === q[0] && m < k)) mine = false; }
      if (mine) lab++;
      dist += q[0];
      if (q[0] <= TOL) { on++; hits[Math.min(PIECES - 1, Math.floor(q[1] * PIECES + 1e-9))]++ /* 1e-9: a dot exactly on a corner belongs to the piece that starts there */; }
    }
    return { label: lab / n, on: on / n, dist: dist / n, cover: hits.filter(function (h) { return h >= MIN_DOTS; }).length / PIECES, hits: hits };
  }

  /* ---------- the noise schedule ---------- */
  var AB = [1];
  for (var b0 = 0; b0 < T; b0++) AB.push(AB[b0] * (1 - (0.001 + (0.2 - 0.001) * b0 / (T - 1))));

  /* ---------- the networks: three hidden layers of 64 ---------- */
  function pack(layers) {
    return layers.map(function (l) {
      var o = l.b.length, n = l.w[0].length, w = new Float64Array(o * n);
      for (var i = 0; i < o; i++) for (var j = 0; j < n; j++) w[i * n + j] = l.w[i][j];
      return { w: w, b: Float64Array.from(l.b), o: o, n: n };
    });
  }
  var NET = {};
  function net(which, x, t, label) {
    var ls = NET[which] || (NET[which] = pack(W[which].layers)), n = x.length / 2, i, j, c, m;
    var side = [];
    for (i = 0; i < 8; i++) side.push(Math.sin(t / T * Math.PI * Math.pow(2, i) / 2));
    for (i = 0; i < 8; i++) side.push(Math.cos(t / T * Math.PI * Math.pow(2, i) / 2));
    if (which === "main") for (i = 0; i < 5; i++) side.push(i === (label === null || label === undefined ? 4 : label) ? 1 : 0);
    /* the level and the label are the same for every dot, so their part of layer 1 is added up once */
    var L = ls[0], base = new Float64Array(L.o), h = new Float64Array(HIDDEN), g = new Float64Array(HIDDEN), out = new Float64Array(2 * n);
    for (i = 0; i < L.o; i++) { var s = L.b[i]; for (j = 0; j < side.length; j++) s += L.w[i * L.n + 2 + j] * side[j]; base[i] = s; }
    for (c = 0; c < n; c++) {
      var x0 = x[2 * c], y0 = x[2 * c + 1];
      for (i = 0; i < HIDDEN; i++) { var v = base[i] + L.w[i * L.n] * x0 + L.w[i * L.n + 1] * y0; h[i] = v / (1 + Math.exp(-v)); }
      for (m = 1; m < 3; m++) {
        var w = ls[m].w, b = ls[m].b;
        for (i = 0; i < HIDDEN; i++) {
          var a = b[i], q = i * HIDDEN;
          for (j = 0; j < HIDDEN; j += 4) a += w[q + j] * h[j] + w[q + j + 1] * h[j + 1] + w[q + j + 2] * h[j + 2] + w[q + j + 3] * h[j + 3];
          g[i] = a / (1 + Math.exp(-a));
        }
        var z = h; h = g; g = z;
      }
      var wl = ls[3].w, bl = ls[3].b, p = bl[0], r = bl[1];
      for (j = 0; j < HIDDEN; j++) { p += wl[j] * h[j]; r += wl[HIDDEN + j] * h[j]; }
      out[2 * c] = p; out[2 * c + 1] = r;
    }
    return out;
  }
  /* classifier-free guidance: the guess without the label, plus scale times the difference the label makes */
  function guided(x, t, label, scale) {
    if (label === null || label === undefined || scale === 0) return net("main", x, t, null);
    var c = net("main", x, t, label);
    if (scale === 1) return c;
    var u = net("main", x, t, null);
    for (var i = 0; i < c.length; i++) c[i] = u[i] + scale * (c[i] - u[i]);
    return c;
  }
  /* the best possible noise guess when the training set is exactly these dots */
  function perfect(dots) {
    var m = dots.length / 2;
    return function (x, t) {
      var a = AB[t], sa = Math.sqrt(a), sn = Math.sqrt(1 - a), o = new Float64Array(x.length), q = new Float64Array(m);
      for (var c = 0; c < x.length; c += 2) {
        var top = -1e300, i, s = 0, gx = 0, gy = 0;
        for (i = 0; i < m; i++) { var u = x[c] - sa * dots[2 * i], v = x[c + 1] - sa * dots[2 * i + 1]; q[i] = -(u * u + v * v) / (2 * (1 - a)); if (q[i] > top) top = q[i]; }
        for (i = 0; i < m; i++) { var e = Math.exp(q[i] - top); s += e; gx += e * dots[2 * i]; gy += e * dots[2 * i + 1]; }
        o[c] = (x[c] - sa * gx / s) / sn; o[c + 1] = (x[c + 1] - sa * gy / s) / sn;
      }
      return o;
    };
  }

  /* ---------- the way back ---------- */
  function times(steps) { var o = []; for (var i = 0; i < steps; i++) o.push(Math.floor(T * (steps - i) / steps + 0.5)); o.push(0); return o; }
  /* f guesses the noise. fresh = add new noise after each step (DDPM); otherwise none is added (DDIM). keep = remember every stage */
  function reverse(f, x, steps, fresh, seed, keep) {
    var ts = times(steps), r = rng((seed || 1) + 100000), path = keep ? [x] : null, info = [];
    for (var i = 0; i < steps; i++) {
      var t = ts[i], s = ts[i + 1], e = f(x, t), y = new Float64Array(x.length);
      var sa = Math.sqrt(AB[t]), sn = Math.sqrt(1 - AB[t]);
      var sig = fresh && s > 0 ? Math.sqrt((1 - AB[s]) / (1 - AB[t]) * (1 - AB[t] / AB[s])) : 0;
      var ta = Math.sqrt(AB[s]), tn = Math.sqrt(Math.max(0, 1 - AB[s] - sig * sig));
      for (var j = 0; j < x.length; j++) y[j] = ta * (x[j] - sn * e[j]) / sa + tn * e[j];
      if (sig) for (j = 0; j < y.length; j++) y[j] += sig * r.normal();
      if (keep) info.push({ t: t, s: s, e: [e[0], e[1]], x: [x[0], x[1]], y: [y[0], y[1]], sig: sig });
      x = y;
      if (keep) path.push(x);
    }
    return keep ? { path: path, info: info, times: ts, end: x } : x;
  }
  function pusher(o) { return function (x, t) { return guided(x, t, o.label, o.lo === undefined || (t >= o.lo && t <= o.hi) ? o.scale : 1); }; }
  var BASE = { label: 0, steps: 50, scale: 1, fresh: false, seed: 1, n: 400 };
  function opts(o) { var r = {}, k; for (k in BASE) r[k] = BASE[k]; for (k in (o || {})) r[k] = o[k]; return r; }
  function make(o, keep) { o = opts(o); return reverse(pusher(o), noise(o.seed, o.n), o.steps, o.fresh, o.seed, keep); }
  /* how many times the network runs for one cloud: the push needs two answers per step */
  function calls(o) {
    o = opts(o);
    return times(o.steps).slice(0, -1).reduce(function (a, t) { var s = o.lo === undefined || (t >= o.lo && t <= o.hi) ? o.scale : 1; return a + (s === 0 || s === 1 ? 1 : 2); }, 0);
  }
  function avg(ms) { var o = {}; ["label", "on", "dist", "cover"].forEach(function (k) { o[k] = ms.reduce(function (a, m) { return a + m[k]; }, 0) / ms.length; }); return o; }
  function five(o) { return avg([1, 2, 3, 4, 5].map(function (s) { var p = opts(o); p.seed = s; return measure(make(p), p.label); })); }
  function gap(a, b) { var s = 0, n = a.length / 2; for (var i = 0; i < n; i++) s += Math.hypot(a[2 * i] - b[2 * i], a[2 * i + 1] - b[2 * i + 1]); return s / n; }

  /* ---------- session 1: noising, and how much of the label survives ---------- */
  function muddy(x, e, t) { var a = Math.sqrt(AB[t]), b = Math.sqrt(1 - AB[t]), o = new Float64Array(x.length); for (var i = 0; i < x.length; i++) o[i] = a * x[i] + b * e[i]; return o; }
  function even(k) { var o = []; for (var i = 0; i < 240; i++) { var p = at(k, (i + 0.5) / 240); o.push(p[0], p[1]); } return Float64Array.from(o); }
  var EVEN = [0, 1, 2, 3].map(even);
  function judge(t, n) {
    n = n || 400;
    var a = AB[t], sa = Math.sqrt(a), v = 2 * (a * 0.0004 + 1 - a), good = 0;
    for (var k = 0; k < 4; k++) {
      var x = muddy(draw(k, n, 11 + k), noise(21 + k, n), t);
      for (var c = 0; c < n; c++) {
        var top = -1, who = 0;
        for (var m = 0; m < 4; m++) {
          var s = 0, E = EVEN[m];
          for (var i = 0; i < 480; i += 2) { var p = x[2 * c] - sa * E[i], q = x[2 * c + 1] - sa * E[i + 1]; s += Math.exp(-(p * p + q * q) / v); }
          if (s > top) { top = s; who = m; }
        }
        if (who === k) good++;
      }
    }
    return good / (4 * n);
  }

  /* ---------- session 2: one clean guess from one noise level ---------- */
  function guess(k, t, n) {
    n = n || 400;
    var x0 = draw(k, n, 5), e = noise(6, n), x = muddy(x0, e, t), p = net("main", x, t, k), ref = perfect(EVEN[k])(x, t);
    var g = new Float64Array(2 * n), i, l = 0, f = 0, cx = 0, cy = 0, size = 0;
    for (i = 0; i < 2 * n; i++) { g[i] = (x[i] - Math.sqrt(1 - AB[t]) * p[i]) / Math.sqrt(AB[t]); l += Math.pow(p[i] - e[i], 2); f += Math.pow(ref[i] - e[i], 2); }
    for (i = 0; i < 480; i += 2) { cx += EVEN[k][i] / 240; cy += EVEN[k][i + 1] / 240; }
    for (i = 0; i < n; i++) size += Math.hypot(g[2 * i] - cx, g[2 * i + 1] - cy);
    return { clean: x0, noisy: x, guess: g, loss: l / (2 * n), floor: f / (2 * n), miss: gap(g, x0), size: size / n };
  }

  /* ---------- session 5: 16 x 16 pictures ---------- */
  var G = 16;
  function raster(k, cx, cy, s) {
    var o = [], p = POLY[k].map(function (q) { return [q[0] * s + cx, q[1] * s + cy]; });
    for (var r = 0; r < G; r++) for (var c = 0; c < G; c++) {
      var x = (c + 0.5) / G * 4 - 2, y = -((r + 0.5) / G * 4 - 2), best = 1e9;
      for (var i = 0; i + 1 < p.length; i++) {
        var dx = p[i + 1][0] - p[i][0], dy = p[i + 1][1] - p[i][1], f = ((x - p[i][0]) * dx + (y - p[i][1]) * dy) / (dx * dx + dy * dy);
        f = f < 0 ? 0 : f > 1 ? 1 : f;
        best = Math.min(best, Math.hypot(x - p[i][0] - f * dx, y - p[i][1] - f * dy));
      }
      o.push(Math.max(0, Math.min(1, 1 - (best - 0.06) / 0.22)));
    }
    return o;
  }
  function bars() { var o = []; for (var i = 0; i < G * G; i++) o.push(Math.floor(i / G) % 4 < 3 && (i % G) % 2 === 0 ? 1 : 0); return o; }
  function squeeze(x, k) {
    var z = SQ.scale, m = SQ.mean, out = m.map(function (v) { return v / z; }), small = [];
    for (var p = 0; p < k; p++) {
      var w = SQ.parts[p], c = 0, i;
      for (i = 0; i < 256; i++) c += (x[i] - m[i] / z) * w[i] / z;
      small.push(c);
      for (i = 0; i < 256; i++) out[i] += c * w[i] / z;
    }
    return { small: small, back: out };
  }
  function rms(a, b) { return Math.sqrt(a.reduce(function (s, v, i) { return s + (v - b[i]) * (v - b[i]); }, 0) / a.length); }

  /* ---------- session 6: copying, and frames ---------- */
  function near(x, dots, tol) {
    var n = x.length / 2, c = 0; tol = tol || 0.05;
    for (var i = 0; i < n; i++) for (var j = 0; j < dots.length; j += 2) if (Math.hypot(x[2 * i] - dots[j], x[2 * i + 1] - dots[j + 1]) <= tol) { c++; break; }
    return c / n;
  }
  function trainingDots(n) { return n === 20 ? Float64Array.from([].concat.apply([], W.copy.dots)) : draw(0, n, 31); }
  function copies(n, who) {
    var d = trainingDots(n), f = who === "perfect" ? perfect(d) : who === "copy" ? function (x, t) { return net("copy", x, t); } : function (x, t) { return guided(x, t, 0, 1); };
    var x = reverse(f, noise(1, 400), 50);
    return { dots: d, made: x, near: near(x, d), chance: near(draw(0, 400, 3), d) };
  }
  function frames(mode, seed, n, count, scale, label) {
    seed = seed || 1; n = n || 200;
    var a = noise(seed, n), b = noise(seed + 1, n), out = [];
    for (var i = 0; i < (count || 8); i++) {
      var z = a, w = 6 * i * Math.PI / 180;
      if (mode === "fresh") z = noise(seed + 10 + i, n);
      if (mode === "turn") { z = new Float64Array(2 * n); for (var j = 0; j < 2 * n; j++) z[j] = Math.cos(w) * a[j] + Math.sin(w) * b[j]; }
      out.push(reverse(pusher({ label: label || 0, scale: scale || 2 }), z, 50));
    }
    return out;
  }
  function jump(fr) { var s = 0; for (var i = 1; i < fr.length; i++) s += gap(fr[i - 1], fr[i]); return s / (fr.length - 1); }

  var API = { T: T, AB: AB, NAMES: NAMES, POLY: POLY, EVEN: EVEN, TOL: TOL, rng: rng, noise: noise, draw: draw, locate: locate, at: at, measure: measure, net: net, guided: guided, perfect: perfect, times: times,
    reverse: reverse, make: make, calls: calls, avg: avg, five: five, gap: gap, muddy: muddy, judge: judge, guess: guess, raster: raster, bars: bars, squeeze: squeeze, rms: rms, near: near, copies: copies, trainingDots: trainingDots, frames: frames, jump: jump };
  if (inNode) { module.exports = API; return; }

  /* ================= PART 2: THE WIDGETS ================= */

  var doc = root.document;
  function $(id) { return doc.getElementById(id); }
  function pc(v) { return Math.round(v * 100) + "%"; }
  function f2(v) { return v.toFixed(2); }
  function f3(v) { return v.toFixed(3); }
  function on(el, ev, fn) { el.addEventListener(ev, fn); }
  var CSS = getComputedStyle(doc.documentElement);
  function col(n) { return CSS.getPropertyValue(n).trim(); }
  var C = { main: col("--indigo"), deep: col("--indigo-deep"), soft: col("--indigo-soft"), tint: col("--indigo-50"), ink: col("--ink"), muted: col("--muted"), faint: col("--faint"), hair: col("--hairline"), am: col("--amber"), ami: col("--amber-ink") };
  var VIEW = 2.6;

  function options(list, now) { return list.map(function (o) { return '<option value="' + o[0] + '"' + (String(o[0]) === String(now) ? " selected" : "") + ">" + o[1] + "</option>"; }).join(""); }
  function shapes(now) { return options(NAMES.map(function (n, i) { return [i, n]; }), now); }
  function pills(list, key) { return list.map(function (p) { return '<button type="button" class="dfm-pill" data-' + key + '="' + p[0] + '">' + p[1] + "</button>"; }).join(""); }
  function lit(el, key, v) { el.querySelectorAll("[data-" + key + "]").forEach(function (b) { var s = b.getAttribute("data-" + key) === String(v); b.classList.toggle("is-on", s); b.setAttribute("aria-pressed", s); }); }
  function nums(list) { return '<div class="dfm-nums">' + list.map(function (n) { return '<div class="dfm-num"><span>' + n[0] + "</span><b>" + n[1] + "</b><i>" + n[2] + "</i></div>"; }).join("") + "</div>"; }
  function head(t, computed, assumed) { return '<div class="dfm-head"><h4>' + t + '</h4><p class="dfm-rail"><b>Computed here:</b> ' + computed + " <b>Assumed:</b> " + assumed + "</p></div>"; }
  function canvas(name, label) { return '<canvas data-c="' + name + '" width="640" height="640" role="img" aria-label="' + label + '"></canvas>'; }

  /* draw one cloud. layers: outline (shape number), dots, second cloud, lines between two clouds, trails, highlighted dots */
  function paint(cv, o) {
    var g = cv.getContext("2d"), S = cv.width, m = function (v) { return (v / VIEW + 1) * S / 2; }, out = 0, i;
    g.clearRect(0, 0, S, S); g.fillStyle = "#FFFFFF"; g.fillRect(0, 0, S, S);
    g.strokeStyle = C.hair; g.lineWidth = 2;
    for (i = -2; i <= 2; i++) { g.beginPath(); g.moveTo(m(i), 0); g.lineTo(m(i), S); g.moveTo(0, m(i)); g.lineTo(S, m(i)); g.stroke(); }
    if (o.outline !== undefined) {
      g.strokeStyle = o.hits ? C.faint : C.am; g.lineWidth = o.hits ? 14 : 16; g.lineJoin = "round"; g.lineCap = "round"; g.beginPath();
      POLY[o.outline].forEach(function (p, j) { g[j ? "lineTo" : "moveTo"](m(p[0]), m(-p[1])); }); g.stroke();
      if (o.hits) for (i = 0; i < PIECES; i++) if (o.hits[i] >= MIN_DOTS) {
        g.strokeStyle = C.am; g.lineWidth = 14; g.lineCap = "butt"; g.beginPath();
        for (var q = 0; q <= 6; q++) { var p = at(o.outline, Math.min(0.999999, (i + q / 6) / PIECES)); g[q ? "lineTo" : "moveTo"](m(p[0]), m(-p[1])); }
        g.stroke();
      }
    }
    if (o.lines) { g.strokeStyle = C.soft; g.lineWidth = 2; for (i = 0; i < 40; i++) { g.beginPath(); g.moveTo(m(o.lines[0][2 * i]), m(-o.lines[0][2 * i + 1])); g.lineTo(m(o.lines[1][2 * i]), m(-o.lines[1][2 * i + 1])); g.stroke(); } }
    if (o.back) { g.fillStyle = C.faint; for (i = 0; i < o.back.length; i += 2) { g.beginPath(); g.arc(m(o.back[i]), m(-o.back[i + 1]), 5, 0, 7); g.fill(); } }
    if (o.trails) for (i = 0; i < 8; i++) { g.strokeStyle = C.ami; g.lineWidth = 3; g.beginPath(); o.trails.forEach(function (x, j) { g[j ? "lineTo" : "moveTo"](m(x[2 * i]), m(-x[2 * i + 1])); }); g.stroke(); }
    if (o.dots) {
      g.fillStyle = o.color || C.main;
      for (i = 0; i < o.dots.length; i += 2) {
        if (Math.abs(o.dots[i]) > VIEW || Math.abs(o.dots[i + 1]) > VIEW) { out++; continue; }
        g.beginPath(); g.arc(m(o.dots[i]), m(-o.dots[i + 1]), o.size || 6, 0, 7); g.fill();
      }
    }
    if (o.rings) { g.strokeStyle = C.ink; g.lineWidth = 3; for (i = 0; i < o.rings.length; i += 2) { g.beginPath(); g.arc(m(o.rings[i]), m(-o.rings[i + 1]), 11, 0, 7); g.stroke(); } }
    return out;
  }
  function pixels(cv, x, lo, hi) {
    var g = cv.getContext("2d"), s = cv.width / G;
    for (var i = 0; i < 256; i++) { var v = Math.max(0, Math.min(1, (x[i] - lo) / (hi - lo))), b = Math.round(255 * (1 - v)); g.fillStyle = "rgb(" + Math.round(b + (255 - b) * 0.13) + "," + b + "," + Math.round(b + (255 - b) * 0.14) + ")"; g.fillRect((i % G) * s, Math.floor(i / G) * s, s + 1, s + 1); }
  }

  /* ---------- session 1: add noise ---------- */
  function mountForward(el) {
    var s = { k: 0, t: 0 };
    el.className = "dfm";
    el.innerHTML = head("Destroy a picture, one level at a time", "400 dots and a 16 x 16 picture mixed with seeded noise, and a judge that knows all four shapes and the noise level.", "the noise amounts, the usual DDPM recipe squeezed from 1,000 levels into 100.") +
      '<div class="dfm-controls"><label class="dfm-f"><span>Shape</span><select data-i="k">' + shapes(0) + '</select></label><label class="dfm-f dfm-wide"><span>Noise level <b data-v="t"></b> of 100</span><input type="range" min="0" max="100" step="1" value="0" data-i="t"></label></div>' +
      '<div class="dfm-pills">' + pills([[0, "Level 0"], [20, "Level 20"], [40, "Level 40"], [60, "Level 60"], [100, "Level 100"]], "p") + "</div>" +
      '<div class="dfm-two"><figure>' + canvas("a", "400 dots at the chosen noise level") + "<figcaption>400 dots. Each one is two numbers.</figcaption></figure><figure>" + canvas("b", "The same shape as a 16 by 16 picture at the chosen noise level") + "<figcaption>The same shape as 256 pixels.</figcaption></figure></div>" +
      '<div data-r="o" aria-live="polite"></div>';
    var px = null;
    function go() {
      el.querySelector('[data-v="t"]').textContent = s.t; el.querySelector('[data-i="t"]').value = s.t; lit(el, "p", s.t);
      var x0 = draw(s.k, 400, 5), e = noise(6, 400), x = muddy(x0, e, s.t), a = Math.sqrt(AB[s.t]), b = Math.sqrt(1 - AB[s.t]);
      paint(el.querySelector('[data-c="a"]'), { dots: x, outline: s.t < 1 ? undefined : s.k });
      if (!px) px = noise(9, 128);
      pixels(el.querySelector('[data-c="b"]'), raster(s.k, 0, 0, 1).map(function (v, i) { return a * (2 * v - 1) + b * px[i]; }), -1.6, 1.6);
      el.querySelector('[data-r="o"]').innerHTML = nums([["Picture kept", f3(a), "multiplies every clean number"], ["Noise mixed in", f3(b), "multiplies every random number"], ["Judge still names the shape", pc(judge(s.t)), "1,600 dots, 25% is a blind guess"]]) +
        '<div class="dfm-math"><b>Dot 1, by hand</b><code>across: ' + f3(a) + " x " + f3(x0[0]) + " + " + f3(b) + " x " + f3(e[0]) + " = " + f3(x[0]) + "\nup:     " + f3(a) + " x " + f3(x0[1]) + " + " + f3(b) + " x " + f3(e[1]) + " = " + f3(x[1]) + "</code></div>";
    }
    on(el, "input", function (e) { var i = e.target.getAttribute("data-i"); if (i) { s[i] = +e.target.value; go(); } });
    on(el, "click", function (e) { var p = e.target.closest("[data-p]"); if (p) { s.t = +p.getAttribute("data-p"); go(); } });
    go();
  }

  /* ---------- session 2: one clean guess ---------- */
  function mountGuess(el) {
    var s = { k: 0, t: 30 };
    el.className = "dfm";
    el.innerHTML = head("One guess at the clean picture", "the trained network guesses the noise in 400 dots it has never seen; the best possible guess is worked out exactly.", "the shapes, the noise recipe and the size of the network.") +
      '<div class="dfm-controls"><label class="dfm-f"><span>Shape</span><select data-i="k">' + shapes(0) + '</select></label><label class="dfm-f dfm-wide"><span>Noise level <b data-v="t"></b> of 100</span><input type="range" min="5" max="100" step="5" value="30" data-i="t"></label></div>' +
      '<div class="dfm-pills">' + pills([[10, "Level 10"], [30, "Level 30"], [60, "Level 60"], [90, "Level 90"], [100, "Level 100"]], "p") + "</div>" +
      '<div class="dfm-one">' + canvas("a", "Noisy dots in grey, the network's clean guesses in violet, the true outline in yellow") + '</div><p class="dfm-note" data-r="n"></p><div data-r="o" aria-live="polite"></div>';
    function go() {
      el.querySelector('[data-v="t"]').textContent = s.t; el.querySelector('[data-i="t"]').value = s.t; lit(el, "p", s.t);
      var g = guess(s.k, s.t), out = paint(el.querySelector('[data-c="a"]'), { outline: s.k, back: g.noisy, dots: g.guess, lines: [g.noisy, g.guess] });
      el.querySelector('[data-r="n"]').innerHTML = "Grey: the noisy dot the network is given. Violet: its guess at the clean dot. Yellow: the true outline." + (out ? " <b>" + out + " guesses are outside the view.</b>" : "");
      el.querySelector('[data-r="o"]').innerHTML = nums([["Average miss", f2(g.miss), "distance from guess to the true clean dot"], ["Guesses sit this far from the middle", f2(g.size), "small means everything is drawn as one blob"], ["Error of the network", f3(g.loss), "average squared error on the noise"], ["Error of the best possible guess", f3(g.floor), "nobody can do better with this noise"]]);
    }
    on(el, "input", function (e) { var i = e.target.getAttribute("data-i"); if (i) { s[i] = +e.target.value; go(); } });
    on(el, "click", function (e) { var p = e.target.closest("[data-p]"); if (p) { s.t = +p.getAttribute("data-p"); go(); } });
    go();
  }

  function quality(m) { return [["On the outline", pc(m.on), "within 0.10 of the asked shape"], ["Outline covered", pc(m.cover), "of 40 equal pieces, 3 dots or more"]]; }

  /* ---------- session 3: walk back ---------- */
  function mountWalk(el) {
    var s = { label: 0, steps: 50, fresh: false, seed: 1, i: 50 }, run, m;
    el.className = "dfm";
    el.innerHTML = head("Walk back from noise", "every step runs the trained network on all 400 dots.", "guidance is off here (scale 1). It arrives in session 4.") +
      '<div class="dfm-controls"><label class="dfm-f"><span>Shape to ask for</span><select data-i="label">' + shapes(0) + '</select></label><label class="dfm-f"><span>Number of steps</span><select data-i="steps">' + options([[2, 2], [3, 3], [5, 5], [10, 10], [20, 20], [50, 50], [100, 100]], 50) + '</select></label><label class="dfm-f"><span>Way of stepping</span><select data-i="fresh">' + options([[0, "no new noise (DDIM)"], [1, "new noise each step (DDPM)"]], 0) + '</select></label><label class="dfm-f dfm-wide"><span>Show step <b data-v="i"></b></span><input type="range" min="0" max="50" value="50" data-i="i"></label><label class="dfm-f"><span>Starting noise</span><select data-i="seed">' + options([[1, "seed 1"], [2, "seed 2"], [3, "seed 3"], [4, "seed 4"], [5, "seed 5"]], 1) + "</select></label></div>" +
      '<div class="dfm-pills"><button type="button" class="dfm-go" data-b="play">Play the walk</button><button type="button" class="dfm-pill" data-b="five">Same start, five step counts</button></div><div class="dfm-one">' + canvas("a", "400 dots walking from noise to the asked shape, with the paths of eight of them") + '</div><div data-r="o" aria-live="polite"></div><div data-r="f" aria-live="polite"></div>';
    function show() {
      el.querySelector('[data-v="i"]').textContent = s.i + " of " + s.steps + ", noise level " + run.times[s.i];
      el.querySelector('[data-i="i"]').value = s.i;
      paint(el.querySelector('[data-c="a"]'), { outline: s.label, dots: run.path[s.i], trails: run.path.slice(0, s.i + 1) });
    }
    function go() {
      run = make(s, true); m = measure(run.end, s.label);
      var r = el.querySelector('[data-i="i"]'); r.max = s.steps; s.i = s.steps; show();
      el.querySelector('[data-r="o"]').innerHTML = nums(quality(m).concat([["Average distance to the outline", f3(m.dist), "after the last step"], ["Network runs", String(calls(s)), "one per step"]]));
      el.querySelector('[data-r="f"]').innerHTML = "";
    }
    var timer = 0;
    on(el, "input", function (e) { var i = e.target.getAttribute("data-i"); if (!i) return; clearInterval(timer); if (i === "i") { s.i = +e.target.value; show(); return; } s[i] = i === "fresh" ? e.target.value === "1" : +e.target.value; go(); });
    on(el, "click", function (e) {
      var b = e.target.closest("[data-b]"); if (!b) return; clearInterval(timer);
      if (b.getAttribute("data-b") === "play") { s.i = 0; show(); timer = setInterval(function () { s.i++; show(); if (s.i >= s.steps) clearInterval(timer); }, Math.max(40, 2400 / s.steps)); return; }
      var ref = make({ label: s.label, steps: 100, fresh: s.fresh, seed: s.seed }), box = el.querySelector('[data-r="f"]'), list = [5, 10, 20, 50, 100];
      box.innerHTML = '<div class="dfm-five">' + list.map(function (n) { return "<figure>" + canvas("n" + n, n + " steps from the same starting noise") + '<figcaption data-n="' + n + '"></figcaption></figure>'; }).join("") + '</div><p class="dfm-note">Same starting noise, same network. "Moved" is how far a dot ends from where the 100-step walk put it.</p>';
      list.forEach(function (n) { var x = make({ label: s.label, steps: n, fresh: s.fresh, seed: s.seed }); paint(box.querySelector('[data-c="n' + n + '"]'), { outline: s.label, dots: x, size: 9 }); box.querySelector('[data-n="' + n + '"]').innerHTML = "<b>" + n + " steps</b><br>moved " + f2(gap(x, ref)); });
    });
    go();
  }

  /* ---------- session 4: the bench ---------- */
  var PRESETS = [
    ["off", "Ignore the word", { scale: 0 }], ["one", "Just the word", { scale: 1 }], ["two", "A little push", { scale: 2 }], ["six", "Too much push", { scale: 6 }],
    ["max", "Far too much", { scale: 12 }], ["few", "Too few steps", { scale: 1, steps: 3 }], ["mid", "Push in the middle only", { scale: 8, lo: 20, hi: 50 }]];
  function verdict(o, m) {
    if (m.dist > 0.25 && o.steps < 10) return "<b>A smear.</b> The jumps are too long, so the dots stop between shapes.";
    if (o.scale === 0) return "<b>All four shapes at once.</b> With the word ignored, the dots spread over everything the network knows.";
    if (m.cover >= 0.9 && m.on >= 0.9) return "<b>The asked shape, nearly all of it.</b>";
    if (m.label >= 0.95 && m.cover < 0.5) return "<b>Clearly the right shape, and mostly the same few places.</b> The label match is high and the variety is gone.";
    if (m.on < 0.5) return "<b>Pushed off the shape.</b> The dots crowd together and leave the outline.";
    if (m.cover < 0.9) return "<b>Parts of the outline are missing.</b>";
    return "<b>Close, with some dots off the line.</b>";
  }
  function mountBench(el) {
    var s = { label: 3, scale: 1, steps: 50, fresh: false, seed: 1, lo: undefined, hi: undefined }, run, m, i, log = [], job = 0;
    el.className = "dfm";
    el.innerHTML = head("Steer with a word", "a trained network of 9,986 numbers runs in your browser for every step and every dot, and every measurement is counted from the finished dots.", "four constructed shapes, and the measuring rules: 0.10 from the line, 40 pieces, 3 dots a piece.") +
      '<div class="dfm-pills" data-r="presets">' + pills(PRESETS.map(function (p) { return [p[0], p[1]]; }), "p") + "</div>" +
      '<div class="dfm-controls"><label class="dfm-f"><span>Word</span><select data-i="label">' + shapes(3) + '</select></label><label class="dfm-f"><span>Guidance scale <b data-v="scale"></b></span><input type="range" min="0" max="12" step="0.5" value="1" data-i="scale"></label><label class="dfm-f"><span>Number of steps</span><select data-i="steps">' + options([[2, 2], [3, 3], [5, 5], [10, 10], [20, 20], [50, 50], [100, 100]], 50) + '</select></label><label class="dfm-f"><span>Way of stepping</span><select data-i="fresh">' + options([[0, "no new noise (DDIM)"], [1, "new noise each step (DDPM)"]], 0) + '</select></label><label class="dfm-f"><span>Push applies at</span><select data-i="mid">' + options([[0, "every noise level"], [1, "levels 20 to 50 only"]], 0) + '</select></label><label class="dfm-f"><span>Starting noise</span><select data-i="seed">' + options([[1, "seed 1"], [2, "seed 2"], [3, "seed 3"], [4, "seed 4"], [5, "seed 5"]], 1) + "</select></label></div>" +
      '<div class="dfm-verdict" data-r="v" aria-live="polite"></div><div class="dfm-side"><div>' + canvas("a", "400 finished dots over the asked outline. Covered pieces are yellow, missing pieces are grey.") + '<label class="dfm-f"><span>Show step <b data-v="i"></b></span><input type="range" min="0" max="50" value="50" data-i="i"></label><p class="dfm-note">Yellow pieces have 3 dots or more. Grey pieces are missing.</p></div><div data-r="o"></div></div>' +
      '<div class="dfm-pills"><button type="button" class="dfm-go" data-b="sweep">Try eight scales, 5 clouds each</button><button type="button" class="dfm-pill" data-b="five">Average 5 clouds</button><button type="button" class="dfm-pill" data-b="hand">Check one step by hand</button></div><div data-r="x" aria-live="polite"></div><div data-r="l"></div>';
    var X = el.querySelector('[data-r="x"]');
    function name() { return NAMES[s.label] + ", scale " + s.scale + ", " + s.steps + " steps" + (s.fresh ? ", new noise" : "") + (s.lo ? ", middle only" : "") + ", seed " + s.seed; }
    function show() {
      el.querySelector('[data-v="i"]').textContent = i + " of " + s.steps + ", noise level " + run.times[i];
      el.querySelector('[data-i="i"]').value = i;
      paint(el.querySelector('[data-c="a"]'), { outline: s.label, dots: run.path[i], hits: i === s.steps ? m.hits : undefined });
    }
    function controls() {
      ["label", "scale", "steps", "seed"].forEach(function (k) { el.querySelector('[data-i="' + k + '"]').value = s[k]; });
      el.querySelector('[data-i="fresh"]').value = s.fresh ? 1 : 0; el.querySelector('[data-i="mid"]').value = s.lo ? 1 : 0;
      el.querySelector('[data-v="scale"]').textContent = s.scale;
      var hit = PRESETS.filter(function (p) { var q = p[2]; return q.scale === s.scale && (q.steps || 50) === s.steps && q.lo === s.lo && !s.fresh; })[0];
      lit(el, "p", hit ? hit[0] : "");
    }
    function go() {
      job++; controls(); run = make(s, true); m = measure(run.end, s.label); i = s.steps;
      el.querySelector('[data-i="i"][type=range]').max = s.steps; show();
      el.querySelector('[data-r="v"]').innerHTML = verdict(s, m);
      el.querySelector('[data-r="o"]').innerHTML = nums([["Label match", pc(m.label), "nearest of the four shapes is the asked one"]].concat(quality(m), [["Network runs", String(calls(s)), "two per step while the push is on"]]));
      X.innerHTML = "";
      log.unshift([name(), m]); log = log.slice(0, 6);
      el.querySelector('[data-r="l"]').innerHTML = '<div class="dfm-scroll"><table class="clean dfm-table"><tr><th>Your last runs</th><th>Label match</th><th>On the outline</th><th>Covered</th></tr>' + log.map(function (r) { return "<tr><td>" + r[0] + "</td><td>" + pc(r[1].label) + "</td><td>" + pc(r[1].on) + "</td><td>" + pc(r[1].cover) + "</td></tr>"; }).join("") + "</table></div>";
    }
    function hand() {
      if (i >= s.steps) i = Math.floor(s.steps * 0.6);
      show();
      var q = run.info[i], x = run.path[i], one = x.slice(0, 2), u = net("main", one, q.t, null), c = net("main", one, q.t, s.label), k = s.lo === undefined || (q.t >= s.lo && q.t <= s.hi) ? s.scale : 1;
      var a = Math.sqrt(AB[q.t]), b = Math.sqrt(1 - AB[q.t]), a2 = Math.sqrt(AB[q.s]), b2 = Math.sqrt(Math.max(0, 1 - AB[q.s] - q.sig * q.sig)), g = u[0] + k * (c[0] - u[0]), clean = (one[0] - b * g) / a;
      function f4(v) { return v.toFixed(4); }
      X.innerHTML = '<div class="dfm-math"><b>Dot 1, across, from level ' + q.t + " to level " + q.s + "</b><code>where the dot is           " + f4(one[0]) + "\nnoise guess, no word       " + f4(u[0]) + "\nnoise guess, with \"" + NAMES[s.label] + "\"  " + f4(c[0]) + "\nguided guess               " + f4(u[0]) + " + " + k + " x (" + f4(c[0]) + " - " + f4(u[0]) + ") = " + f4(g) + "\nclean guess                (" + f4(one[0]) + " - " + f4(b) + " x " + f4(g) + ") / " + f4(a) + " = " + f4(clean) + "\nnext position              " + f4(a2) + " x " + f4(clean) + " + " + f4(b2) + " x " + f4(g) + " = " + f4(a2 * clean + b2 * g) + (q.sig ? "\nplus new noise             gives " + f4(q.y[0]) : "") + '</code><p class="dfm-note">Move the step slider and press the button again to check another step.</p></div>';
    }
    function sweep() {
      var mine = ++job, list = [0, 1, 2, 3, 4, 6, 8, 12], res = [], acc = [], seed = 1, o = opts(s);
      function chart() {
        var x = function (w) { return 60 + w * 45; }, y = function (v) { return 210 - v * 170; }, t = "";
        [0, 0.5, 1].forEach(function (v) { t += '<path d="M60 ' + y(v) + 'H610" stroke="' + C.hair + '" stroke-width="1.5"/><text x="52" y="' + (y(v) + 4) + '" text-anchor="end">' + pc(v) + "</text>"; });
        list.forEach(function (w) { t += '<text x="' + x(w) + '" y="230" text-anchor="middle">' + w + "</text>"; });
        [["label", C.main, ""], ["cover", C.ami, "7 5"]].forEach(function (q) { if (res.length > 1) t += '<path fill="none" stroke="' + q[1] + '" stroke-width="3.5" stroke-dasharray="' + q[2] + '" d="' + res.map(function (r, j) { return (j ? "L" : "M") + x(list[j]) + " " + y(r[q[0]]); }).join(" ") + '"/>'; res.forEach(function (r, j) { t += '<circle cx="' + x(list[j]) + '" cy="' + y(r[q[0]]) + '" r="4.5" fill="' + q[1] + '"/>'; }); });
        X.innerHTML = '<div class="dfm-scroll"><svg viewBox="0 0 640 262" class="dfm-chart" role="img" aria-label="Label match and coverage at eight guidance scales"><path d="M60 20H88" stroke="' + C.main + '" stroke-width="3.5"/><text x="94" y="24">label match</text><path d="M200 20H228" stroke="' + C.ami + '" stroke-width="3.5" stroke-dasharray="7 5"/><text x="234" y="24">outline covered</text>' + t + '<text x="335" y="254" text-anchor="middle">guidance scale, ' + NAMES[o.label] + ", " + o.steps + ' steps</text></svg></div><p class="dfm-note">' + (res.length < list.length ? "Working: " + res.length + " of 8 scales." : "Done. Each point is the average of 5 clouds of 400 dots.") + "</p>" + (res.length ? '<div class="dfm-scroll"><table class="clean dfm-table"><tr><th>Scale</th>' + res.map(function (r, j) { return "<th>" + list[j] + "</th>"; }).join("") + "</tr>" + [["label", "Label match"], ["on", "On the outline"], ["cover", "Covered"]].map(function (q) { return "<tr><td>" + q[1] + "</td>" + res.map(function (r) { return "<td>" + pc(r[q[0]]) + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>" : "");
      }
      chart();
      (function next() {
        if (mine !== job) return;
        o.scale = list[res.length]; o.seed = seed; acc.push(measure(make(o), o.label));
        if (seed++ === 5) { res.push(avg(acc)); acc = []; seed = 1; chart(); }
        if (res.length < list.length) setTimeout(next, 0);
      })();
    }
    on(el, "input", function (e) { var k = e.target.getAttribute("data-i"); if (k === "i") { i = +e.target.value; show(); } if (k === "scale") el.querySelector('[data-v="scale"]').textContent = e.target.value; });
    on(el, "change", function (e) {
      var k = e.target.getAttribute("data-i"), v = +e.target.value; if (!k || k === "i") return;
      if (k === "fresh") s.fresh = v === 1; else if (k === "mid") { s.lo = v ? 20 : undefined; s.hi = v ? 50 : undefined; } else s[k] = v;
      go();
    });
    on(el, "click", function (e) {
      var p = e.target.closest("[data-p]"), b = e.target.closest("[data-b]");
      if (p) { var q = PRESETS.filter(function (r) { return r[0] === p.getAttribute("data-p"); })[0][2]; s.scale = q.scale; s.steps = q.steps || 50; s.lo = q.lo; s.hi = q.hi; s.fresh = false; go(); }
      if (!b) return;
      b = b.getAttribute("data-b");
      if (b === "sweep") sweep();
      if (b === "hand") { job++; hand(); }
      if (b === "five") { job++; var r = five(s); X.innerHTML = '<p class="dfm-verdict"><b>Average of 5 clouds:</b> label match ' + pc(r.label) + ", on the outline " + pc(r.on) + ", covered " + pc(r.cover) + ". (" + name().replace(/, seed \d/, ", seeds 1 to 5") + ")</p>"; }
    });
    go();
  }

  /* ---------- session 5: squeeze a picture ---------- */
  function mountSqueeze(el) {
    var s = { p: 0, k: 32 }, LIST = [["ring", function () { return raster(0, 0, 0, 0.9); }], ["square", function () { return raster(1, 0, 0, 0.9); }], ["triangle", function () { return raster(2, 0, 0, 0.9); }], ["wave", function () { return raster(3, 0, 0, 0.9); }], ["tiny ring", function () { return raster(0, 0.5, 0.5, 0.3); }], ["fine bars", bars]];
    el.className = "dfm";
    el.innerHTML = head("Squeeze a picture, then open it again", "the compression, the rebuilt picture and the error.", "the compressor is the simplest kind (principal component analysis) and learned from 2,000 constructed outlines. Image models use a trained network for the same job.") +
      '<div class="dfm-pills">' + pills(LIST.map(function (l, i) { return [i, l[0]]; }), "p") + '</div><div class="dfm-controls"><label class="dfm-f dfm-wide"><span>Numbers kept <b data-v="k"></b> of 256</span><input type="range" min="0" max="5" step="1" value="4" data-i="k"></label></div>' +
      '<div class="dfm-three"><figure>' + canvas("a", "The original 16 by 16 picture") + "<figcaption>Original: 256 numbers</figcaption></figure><figure>" + canvas("b", "The compressed numbers as a block of cells") + '<figcaption data-r="c"></figcaption></figure><figure>' + canvas("d", "The picture rebuilt from the compressed numbers") + '<figcaption>Rebuilt</figcaption></figure></div><div data-r="o" aria-live="polite"></div>';
    var KS = [2, 4, 8, 16, 32, 64];
    function go() {
      var x = LIST[s.p][1](), q = squeeze(x, s.k), e = rms(x, q.back), g = el.querySelector('[data-c="b"]').getContext("2d"), side = Math.ceil(Math.sqrt(s.k)), z = 640 / side, big = Math.max.apply(null, q.small.map(Math.abs));
      lit(el, "p", s.p); el.querySelector('[data-v="k"]').textContent = s.k;
      pixels(el.querySelector('[data-c="a"]'), x, 0, 1); pixels(el.querySelector('[data-c="d"]'), q.back, 0, 1);
      g.fillStyle = "#FFFFFF"; g.fillRect(0, 0, 640, 640);
      q.small.forEach(function (v, i) { g.globalAlpha = 0.12 + 0.88 * Math.abs(v) / big; g.fillStyle = v < 0 ? C.am : C.main; g.fillRect((i % side) * z + 3, Math.floor(i / side) * z + 3, z - 6, z - 6); }); g.globalAlpha = 1;
      el.querySelector('[data-r="c"]').textContent = "Squeezed: " + s.k + " numbers";
      el.querySelector('[data-r="o"]').innerHTML = nums([["Fewer numbers", f1x(256 / s.k), "256 divided by " + s.k], ["Error after opening", f3(e), "0 is perfect, on pixels from 0 to 1"], ["Verdict", e < 0.05 ? "good" : e < 0.12 ? "blurred" : "lost", "below 0.05 good, below 0.12 blurred"]]);
    }
    function f1x(v) { return v + "x"; }
    on(el, "input", function (e) { if (e.target.getAttribute("data-i") === "k") { s.k = KS[+e.target.value]; go(); } });
    on(el, "click", function (e) { var p = e.target.closest("[data-p]"); if (p) { s.p = +p.getAttribute("data-p"); go(); } });
    go();
  }

  /* ---------- session 6: copies ---------- */
  function mountCopy(el) {
    var s = { n: 20, who: "perfect" };
    el.className = "dfm";
    el.innerHTML = head("Is it drawing, or handing back?", "400 new dots, and how many land within 0.05 of a training dot.", "a ring, and training sets of 5 to 400 constructed dots.") +
      '<div class="dfm-controls"><label class="dfm-f"><span>Training dots</span><select data-i="n">' + options([[5, "5"], [20, "20"], [100, "100"], [400, "400"]], 20) + '</select></label><label class="dfm-f dfm-wide"><span>Who makes the new dots</span><select data-i="who">' + options([["perfect", "a perfect score on these training dots"], ["copy", "a real network trained on these 20 dots only"], ["main", "the network trained on endless fresh dots"]], "perfect") + "</select></label></div>" +
      '<div class="dfm-one">' + canvas("a", "New dots in violet, training dots as black circles") + '</div><p class="dfm-note">Black circles: training dots. Violet: 400 new dots.</p><div data-r="o" aria-live="polite"></div>';
    function go() {
      if (s.who === "copy") s.n = 20;
      el.querySelector('[data-i="n"]').value = s.n;
      var c = copies(s.n, s.who);
      paint(el.querySelector('[data-c="a"]'), { outline: 0, dots: c.made, rings: c.dots });
      el.querySelector('[data-r="o"]').innerHTML = nums([["New dots that sit on a training dot", pc(c.near), "within 0.05"], ["What fresh ring dots would score", pc(c.chance), "by falling near one without copying"]]);
    }
    on(el, "change", function (e) { var i = e.target.getAttribute("data-i"); if (i === "n") { s.n = +e.target.value; if (s.who === "copy" && s.n !== 20) { s.who = "perfect"; el.querySelector('[data-i="who"]').value = "perfect"; } } if (i === "who") s.who = e.target.value; if (i) go(); });
    go();
  }

  /* ---------- session 6: frames ---------- */
  function mountFrames(el) {
    var s = { mode: "fresh" }, store = {};
    el.className = "dfm";
    el.innerHTML = head("Eight frames of the same request", "each frame is a full 50-step walk with the word ring and scale 2.", "one dot stands for one picture, so its path stands for a clip.") +
      '<div class="dfm-pills">' + pills([["fresh", "New noise for every frame"], ["same", "The same noise for every frame"], ["turn", "Noise that turns a little each frame"]], "p") + '</div><div class="dfm-one">' + canvas("a", "Paths of eight dots through eight frames") + '</div><p class="dfm-note">Each line follows one dot through the eight frames.</p><div data-r="o" aria-live="polite"></div>';
    function go() {
      lit(el, "p", s.mode);
      var f = store[s.mode] || (store[s.mode] = frames(s.mode)), j = jump(f);
      paint(el.querySelector('[data-c="a"]'), { outline: 0, dots: f[7].slice(0, 16), trails: f, size: 11 });
      el.querySelector('[data-r="o"]').innerHTML = nums([["Average jump between frames", f2(j), "the ring is 2.40 wide"], ["What you would see", j > 0.5 ? "flicker" : j === 0 ? "a still" : "a drift", j > 0.5 ? "a new picture every frame" : j === 0 ? "nothing ever moves" : "small moves, but nobody chose them"]]);
    }
    on(el, "click", function (e) { var p = e.target.closest("[data-p]"); if (p) { s.mode = p.getAttribute("data-p"); go(); } });
    go();
  }

  function boot() {
    var M = { "dfm-forward": mountForward, "dfm-guess": mountGuess, "dfm-walk": mountWalk, "dfm-bench": mountBench, "dfm-squeeze": mountSqueeze, "dfm-copy": mountCopy, "dfm-frames": mountFrames };
    for (var k in M) if ($(k)) M[k]($(k));
  }
  if (doc.readyState === "loading") on(doc, "DOMContentLoaded", boot); else boot();
})(typeof window !== "undefined" ? window : this);
