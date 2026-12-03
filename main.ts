// Nonogram solver: exact line solving + probing + DFS for small puzzles,
// simulated annealing (min-flip line distance) + chain endgame for the rest.
// One file, no dependencies. Deterministic: fixed seeds and fixed iteration
// counts; wall clock is only used as an emergency brake near the 60s budget.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const START = Date.now();
const TIME_LIMIT_MS = 48000;

// ---------------------------------------------------------------- puzzle IO
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/).map(Number);
  const width = parts[0];
  const height = parts[1];
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(p, g) {
  let out = '';
  for (let y = 0; y < p.height; y++) {
    for (let x = 0; x < p.width; x++) out += g[y * p.width + x] === 1 ? '#' : '.';
    out += '\n';
  }
  return out;
}

function fnv(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

function mulberry(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------- exact solver
// Cells: 0 unknown, 1 filled, 2 empty. solveLine writes every cell that is the
// same in all placements of the clue into out; returns false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const fwd = [];
  for (let j = 0; j <= k; j++) fwd.push(new Uint8Array(L + 1));
  fwd[0][0] = 1;
  for (let i = 1; i <= L; i++) fwd[0][i] = line[i - 1] !== 1 ? fwd[0][i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 0; i <= L; i++) {
      let ok = 0;
      if (i > 0 && line[i - 1] !== 1 && fwd[j][i - 1]) ok = 1;
      const s = i - len;
      if (s >= 0) {
        let free = true;
        for (let t = s; t < i; t++) if (line[t] === 2) { free = false; break; }
        if (free) {
          if (j === 1) { if (fwd[0][s]) ok = 1; }
          else if (s >= 1 && line[s - 1] !== 1 && fwd[j - 1][s - 1]) ok = 1;
        }
      }
      fwd[j][i] = ok;
    }
  }
  if (!fwd[k][L]) return false;
  const bwd = [];
  for (let j = 0; j <= k; j++) bwd.push(new Uint8Array(L + 1));
  bwd[k][L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k][i] = line[i] !== 1 ? bwd[k][i + 1] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L; i >= 0; i--) {
      let ok = 0;
      if (i < L && line[i] !== 1 && bwd[j][i + 1]) ok = 1;
      const e = i + len;
      if (e <= L) {
        let free = true;
        for (let t = i; t < e; t++) if (line[t] === 2) { free = false; break; }
        if (free) {
          if (j === k - 1) { if (bwd[k][e]) ok = 1; }
          else if (e < L && line[e] !== 1 && bwd[j + 1][e + 1]) ok = 1;
        }
      }
      bwd[j][i] = ok;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] !== 0) { out[c] = line[c]; continue; }
    let canE = false;
    let canF = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j][c] && bwd[j][c + 1]) { canE = true; break; }
    }
    for (let j = 0; j < k && !canF; j++) {
      const len = clue[j];
      for (let s = c - len + 1; s <= c; s++) {
        if (s < 0 || s + len > L) continue;
        let free = true;
        for (let t = s; t < s + len; t++) if (line[t] === 2) { free = false; break; }
        if (!free) continue;
        const left = j === 0 ? fwd[0][s] : (s >= 1 && line[s - 1] !== 1 && fwd[j][s - 1]);
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k][e] : (e < L && line[e] !== 1 && bwd[j + 1][e + 1]);
        if (right) { canF = true; break; }
      }
    }
    if (!canE && !canF) return false;
    out[c] = canF && canE ? 0 : canF ? 1 : 2;
  }
  return true;
}

function lineSolve(p, g) {
  const W = p.width;
  const H = p.height;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = g[y * W + x]; if (rowBuf[x] === 0) unk++; }
      if (!unk) continue;
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { g[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = g[y * W + x]; if (colBuf[y] === 0) unk++; }
      if (!unk) continue;
      if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { g[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === 0) return 'stuck';
  return 'solved';
}

function probe(p, g) {
  let r = lineSolve(p, g);
  if (r !== 'stuck') return r;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== 0) continue;
      const res = {};
      for (const v of [1, 2]) {
        const gg = g.slice();
        gg[cell] = v;
        res[v] = lineSolve(p, gg);
        if (res[v] === 'solved') { g.set(gg); return 'solved'; }
      }
      if (res[1] === 'contradiction' && res[2] === 'contradiction') return 'contradiction';
      if (res[1] === 'contradiction') {
        g[cell] = 2; moved = true;
        const rr = lineSolve(p, g);
        if (rr !== 'stuck') return rr;
      } else if (res[2] === 'contradiction') {
        g[cell] = 1; moved = true;
        const rr = lineSolve(p, g);
        if (rr !== 'stuck') return rr;
      }
    }
  }
  return 'stuck';
}

function dfsSearch(p, start, budget) {
  let nodes = 0;
  function branchCell(g) {
    let best = -1;
    let bestN = Infinity;
    for (let y = 0; y < p.height; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < p.width; x++) {
        if (g[y * p.width + x] === 0) { n++; if (first < 0) first = y * p.width + x; }
      }
      if (n > 0 && n < bestN) { bestN = n; best = first; }
    }
    for (let x = 0; x < p.width; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < p.height; y++) {
        if (g[y * p.width + x] === 0) { n++; if (first < 0) first = y * p.width + x; }
      }
      if (n > 0 && n < bestN) { bestN = n; best = first; }
    }
    return best;
  }
  function visit(g) {
    if (++nodes > budget) return null;
    const r = lineSolve(p, g);
    if (r === 'contradiction') return null;
    if (r === 'solved') return g;
    const cell = branchCell(g);
    for (const v of [1, 2]) {
      const gg = g.slice();
      gg[cell] = v;
      const s = visit(gg);
      if (s) return s;
      if (nodes > budget) return null;
    }
    return null;
  }
  return visit(start.slice());
}

// ---------------------------------------------------------------- SA helpers
// Min flips needed for one line to match its clue (DP over block/run state).
function makeCost(clue) {
  const k = clue.length;
  const off = new Int32Array(k + 2);
  let S = 1;
  for (let j = 0; j < k; j++) { off[j] = S - 1; S += clue[j] + 1; }
  off[k] = S - 1;
  const INF = 1e9;
  const dp = new Int32Array(S);
  const nd = new Int32Array(S);
  return function (a) {
    if (k === 0) { let c = 0; for (let i = 0; i < a.length; i++) c += a[i]; return c; }
    dp.fill(INF);
    dp[off[0]] = 0;
    for (let pos = 0; pos < a.length; pos++) {
      nd.fill(INF);
      const av = a[pos];
      for (let j = 0; j < k; j++) {
        const bj = clue[j];
        const base = off[j];
        for (let r = 0; r <= bj; r++) {
          const c = dp[base + r];
          if (c === INF) continue;
          if (r === 0) {
            const nc = c + (av ? 1 : 0);
            if (nc < nd[base]) nd[base] = nc;
            const nc1 = c + (av ? 0 : 1);
            const nk = base + 1;
            if (nc1 < nd[nk]) nd[nk] = nc1;
          } else if (r === bj) {
            // Block is complete: only an empty cell may follow (a filled cell
            // would make the run longer than the clue allows).
            const nb = off[j + 1];
            const nc = c + (av ? 1 : 0);
            if (nc < nd[nb]) nd[nb] = nc;
          } else {
            const nc1 = c + (av ? 0 : 1);
            const nk = base + r + 1;
            if (nc1 < nd[nk]) nd[nk] = nc1;
          }
        }
      }
      const cfin = dp[S - 1];
      if (cfin !== INF) {
        const nc = cfin + (av ? 1 : 0);
        if (nc < nd[S - 1]) nd[S - 1] = nc;
      }
      dp.set(nd);
    }
    let best = dp[S - 1];
    const v = dp[off[k - 1] + clue[k - 1]];
    if (v < best) best = v;
    return best;
  };
}

// Sample a uniformly random placement of the clue in a line of length L.
function samplePlacement(clue, L, rnd) {
  const k = clue.length;
  const memo = new Map();
  function cnt(j, pos) {
    if (j === k) return 1;
    const key = j * 1000 + pos;
    if (memo.has(key)) return memo.get(key);
    let t = 0;
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (j === k - 1) t += 1;
      else if (s + len < L) t += cnt(j + 1, s + len + 1);
    }
    memo.set(key, t);
    return t;
  }
  const a = new Uint8Array(L);
  let pos = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const opts = [];
    let tot = 0;
    for (let s = pos; s + len <= L; s++) {
      const w = j === k - 1 ? 1 : (s + len < L ? cnt(j + 1, s + len + 1) : 0);
      if (w > 0) { opts.push([s, w]); tot += w; }
    }
    let r = rnd() * tot;
    let pick = opts[0][0];
    for (const o of opts) { r -= o[1]; if (r <= 0) { pick = o[0]; break; } }
    for (let t = 0; t < len; t++) a[pick + t] = 1;
    pos = pick + len + 1;
  }
  return a;
}

// ---------------------------------------------------------------- endgame DFS
// From a near-solved grid (total cost small), search flip chains: fixing one
// violated line breaks the crossing line, and so on, until a flip closes the
// chain by fixing two violated lines at once. Deterministic, node-capped.
function endgame(p, g, maxDepth, costCap, maxNodes) {
  const W = p.width;
  const H = p.height;
  const rowFn = p.rows.map(makeCost);
  const colFn = p.cols.map(makeCost);
  const rowCost = new Int32Array(H);
  const colCost = new Int32Array(W);
  const rl = new Uint8Array(Math.max(W, H));
  const cl = new Uint8Array(Math.max(W, H));
  function compute() {
    let t = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rl[x] = g[y * W + x];
      rowCost[y] = rowFn[y](rl.subarray(0, W));
      t += rowCost[y];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) cl[y] = g[y * W + x];
      colCost[x] = colFn[x](cl.subarray(0, H));
      t += colCost[x];
    }
    return t;
  }
  let total = compute();
  if (total === 0) return true;
  const visited = new Set();
  let nodes = 0;
  function hash() {
    let h = 2166136261;
    for (let i = 0; i < g.length; i++) { h ^= g[i] + 1; h = Math.imul(h, 16777619); }
    return h >>> 0;
  }
  function dfs(depth) {
    nodes++;
    if (nodes > maxNodes) return false;
    if (total === 0) return true;
    if (depth >= maxDepth) return false;
    const h = hash();
    if (visited.has(h)) return false;
    visited.add(h);
    let isRow = true;
    let idx = -1;
    for (let y = 0; y < H; y++) if (rowCost[y] > 0) { idx = y; break; }
    if (idx < 0) {
      isRow = false;
      for (let x = 0; x < W; x++) if (colCost[x] > 0) { idx = x; break; }
    }
    if (idx < 0) return total === 0;
    const cands = [];
    const L = isRow ? W : H;
    for (let i = 0; i < L; i++) {
      const x = isRow ? i : idx;
      const y = isRow ? idx : i;
      const cell = y * W + x;
      g[cell] ^= 1;
      let nl;
      if (isRow) {
        for (let xx = 0; xx < W; xx++) rl[xx] = g[y * W + xx];
        nl = rowFn[y](rl.subarray(0, W));
      } else {
        for (let yy = 0; yy < H; yy++) cl[yy] = g[yy * W + x];
        nl = colFn[x](cl.subarray(0, H));
      }
      const oldLine = isRow ? rowCost[y] : colCost[x];
      const perpBad = isRow ? colCost[x] > 0 : rowCost[y] > 0;
      g[cell] ^= 1;
      if (nl < oldLine || perpBad) cands.push({ x, y, nl, perpBad });
    }
    cands.sort((a, b) => (a.nl - b.nl) || ((b.perpBad ? 1 : 0) - (a.perpBad ? 1 : 0)));
    for (const c of cands) {
      const cell = c.y * W + c.x;
      const oldR = rowCost[c.y];
      const oldC = colCost[c.x];
      g[cell] ^= 1;
      for (let xx = 0; xx < W; xx++) rl[xx] = g[c.y * W + xx];
      for (let yy = 0; yy < H; yy++) cl[yy] = g[yy * W + c.x];
      const newR = rowFn[c.y](rl.subarray(0, W));
      const newC = colFn[c.x](cl.subarray(0, H));
      const nt = total + (newR - oldR) + (newC - oldC);
      if (nt <= costCap) {
        const pr = rowCost[c.y];
        const pc = colCost[c.x];
        rowCost[c.y] = newR;
        colCost[c.x] = newC;
        const ot = total;
        total = nt;
        if (dfs(depth + 1)) return true;
        total = ot;
        rowCost[c.y] = pr;
        colCost[c.x] = pc;
      }
      g[cell] ^= 1;
    }
    return false;
  }
  return dfs(0);
}

// ---------------------------------------------------------------- simulated annealing
function anneal(p, seed, cycleIters, maxCycles) {
  const W = p.width;
  const H = p.height;
  const rnd = mulberry(seed);
  const rowFn = p.rows.map(makeCost);
  const colFn = p.cols.map(makeCost);
  let g = new Uint8Array(W * H);
  for (let i = 0; i < g.length; i++) g[i] = rnd() < 0.5 ? 1 : 0;
  const rl = new Uint8Array(Math.max(W, H));
  const cl = new Uint8Array(Math.max(W, H));
  const rowCost = new Int32Array(H);
  const colCost = new Int32Array(W);
  function recompute() {
    let t = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rl[x] = g[y * W + x];
      rowCost[y] = rowFn[y](rl.subarray(0, W));
      t += rowCost[y];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) cl[y] = g[y * W + x];
      colCost[x] = colFn[x](cl.subarray(0, H));
      t += colCost[x];
    }
    return t;
  }
  let total = recompute();
  let best = total;
  let bestGrid = g.slice();
  for (let cycle = 0; cycle < maxCycles; cycle++) {
    for (let it = 0; it < cycleIters; it++) {
      if (total === 0) return { solved: g, best: bestGrid, bestCost: 0 };
      // Emergency brake only: on a slower machine, stop annealing rather
      // than overrun the 60s wall budget (fixed iteration counts keep the
      // normal path deterministic).
      if ((it & 65535) === 0 && Date.now() - START > 45000) break;
      const T = 2.5 * Math.pow(0.02, it / cycleIters);
      if (rnd() < 0.2) {
        // Rectangle swap: four coordinated flips (two rows x two columns).
        const y1 = (rnd() * H) | 0;
        const y2 = (rnd() * H) | 0;
        if (y1 === y2) continue;
        const x1 = (rnd() * W) | 0;
        const x2 = (rnd() * W) | 0;
        if (x1 === x2) continue;
        const a = g[y1 * W + x1];
        const b = g[y1 * W + x2];
        const c = g[y2 * W + x1];
        const d = g[y2 * W + x2];
        if (!(a === d && b === c && a !== b)) continue;
        const oldR1 = rowCost[y1];
        const oldR2 = rowCost[y2];
        const oldC1 = colCost[x1];
        const oldC2 = colCost[x2];
        g[y1 * W + x1] ^= 1; g[y1 * W + x2] ^= 1; g[y2 * W + x1] ^= 1; g[y2 * W + x2] ^= 1;
        for (let xx = 0; xx < W; xx++) rl[xx] = g[y1 * W + xx];
        const nR1 = rowFn[y1](rl.subarray(0, W));
        for (let xx = 0; xx < W; xx++) rl[xx] = g[y2 * W + xx];
        const nR2 = rowFn[y2](rl.subarray(0, W));
        for (let yy = 0; yy < H; yy++) cl[yy] = g[yy * W + x1];
        const nC1 = colFn[x1](cl.subarray(0, H));
        for (let yy = 0; yy < H; yy++) cl[yy] = g[yy * W + x2];
        const nC2 = colFn[x2](cl.subarray(0, H));
        const delta = (nR1 + nR2 + nC1 + nC2) - (oldR1 + oldR2 + oldC1 + oldC2);
        if (delta <= 0 || rnd() < Math.exp(-delta / T)) {
          rowCost[y1] = nR1; rowCost[y2] = nR2; colCost[x1] = nC1; colCost[x2] = nC2;
          total += delta;
          if (total < best) { best = total; bestGrid = g.slice(); }
        } else {
          g[y1 * W + x1] ^= 1; g[y1 * W + x2] ^= 1; g[y2 * W + x1] ^= 1; g[y2 * W + x2] ^= 1;
        }
        continue;
      }
      let isRow;
      let idx;
      let ok = false;
      for (let t = 0; t < 30; t++) {
        if (rnd() < 0.5) {
          idx = (rnd() * H) | 0;
          if (rowCost[idx] > 0) { isRow = true; ok = true; break; }
        } else {
          idx = (rnd() * W) | 0;
          if (colCost[idx] > 0) { isRow = false; ok = true; break; }
        }
      }
      if (!ok) continue;
      let x;
      let y;
      if (isRow) { y = idx; x = (rnd() * W) | 0; } else { x = idx; y = (rnd() * H) | 0; }
      const cell = y * W + x;
      const oldR = rowCost[y];
      const oldC = colCost[x];
      g[cell] ^= 1;
      for (let xx = 0; xx < W; xx++) rl[xx] = g[y * W + xx];
      for (let yy = 0; yy < H; yy++) cl[yy] = g[yy * W + x];
      const newR = rowFn[y](rl.subarray(0, W));
      const newC = colFn[x](cl.subarray(0, H));
      const delta = (newR + newC) - (oldR + oldC);
      if (delta <= 0 || rnd() < Math.exp(-delta / T)) {
        rowCost[y] = newR;
        colCost[x] = newC;
        total += delta;
        if (total < best) { best = total; bestGrid = g.slice(); }
      } else {
        g[cell] ^= 1;
      }
    }
    if (best <= 8) {
      const gg = bestGrid.slice();
      if (endgame(p, gg, 20, Math.min(8, best + 4), 200000)) {
        return { solved: gg, best: bestGrid, bestCost: 0 };
      }
    }
    g = bestGrid.slice();
    total = recompute();
  }
  return { solved: null, best: bestGrid, bestCost: best };
}

// ---------------------------------------------------------------- per-puzzle driver
function solveOne(p, text) {
  const baseSeed = fnv(text);
  const g0 = new Int8Array(p.width * p.height);
  const r = lineSolve(p, g0);
  if (r === 'solved') return g0;
  let unk = 0;
  for (const v of g0) if (v === 0) unk++;
  if (unk <= 300) {
    const g1 = g0.slice();
    const pr = probe(p, g1);
    if (pr === 'solved') return g1;
    let unk1 = 0;
    for (const v of g1) if (v === 0) unk1++;
    if (pr === 'stuck' && unk1 <= 300) {
      const s = dfsSearch(p, g1, 50000);
      if (s) return s;
    }
  }
  const maxSide = Math.max(p.width, p.height);
  if (maxSide <= 50) {
    // Medium: one long annealing run (cell flips + rectangle swaps).
    const res = anneal(p, baseSeed, 1000000, 1);
    if (res.solved) return res.solved;
    return res.best;
  }
  // Large: short attempts with fresh seeds; endgame closes cost<=2.
  let bestGrid = null;
  let bestCost = Infinity;
  for (let attempt = 0; attempt < 2; attempt++) {
    if (Date.now() - START > TIME_LIMIT_MS) break;
    const res = anneal(p, (baseSeed + attempt * 7919) >>> 0, 100000, 1);
    if (res.solved) return res.solved;
    if (res.bestCost < bestCost) { bestCost = res.bestCost; bestGrid = res.best; }
    if (bestCost <= 2) {
      const gg = bestGrid.slice();
      if (endgame(p, gg, 20, 6, 200000)) return gg;
    }
  }
  if (bestGrid) return bestGrid;
  // Fallback: all-empty grid (valid format, zero points).
  return new Int8Array(p.width * p.height);
}

// ---------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const sol = solveOne(p, text);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, sol));
}
