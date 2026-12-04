// Deterministic nonogram solver — round 2 repair (2026-12-04).
//
// Reads puzzles from MAKEFUN_INPUT_DIR/<id>/puzzle.txt and writes
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt, one '#' / '.' row per line.
//
// Determinism contract: the output is a pure function of the puzzle text.
// No wall-clock anywhere (no Date, no performance.now), no Math.random,
// no network, no unordered iteration. All randomness comes from a
// mulberry32 PRNG seeded by an FNV-1a hash of the puzzle text, and every
// search budget is a fixed count (nodes / iterations), never a duration.
// The previous entry was rejected on run_deterministic because its
// simulated annealing stopped on a wall-clock brake, so two grading runs
// on different-speed workers stopped at different iteration counts and
// produced different grids. That failure mode is removed here by design.
//
// Method: exact line solving (forward/backward state DP, no placement
// enumeration) + propagation + probing DFS for small puzzles; seeded
// simulated annealing with an O(n) run-length line cost (zero exactly when
// the line satisfies its clue) for the puzzles the exact search cannot
// close within its fixed node budget.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- seeded RNG
function fnv1a(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function (): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------ line state machine
// A line of n cells with clue blocks clue[0..m-1]. State (b, r): b blocks
// completed, r = run length of the block currently being filled (0 means
// between blocks). States are enumerated b-major, r in 0..clue[b], plus a
// final state (m, 0).
interface LineMachine {
  nStates: number;
  start: number;
  trans0: Int32Array;
  trans1: Int32Array;
  accept: Uint8Array;
}

const machineCache = new Map<string, LineMachine>();

function buildMachine(clue: number[]): LineMachine {
  const key = clue.join(',');
  const hit = machineCache.get(key);
  if (hit) return hit;
  const m = clue.length;
  const base: number[] = new Array(m + 1);
  base[0] = 0;
  for (let b = 0; b < m; b++) base[b + 1] = base[b]! + clue[b]! + 1;
  const nStates = base[m]! + 1; // +1 for the final state (m, 0)
  const trans0 = new Int32Array(nStates).fill(-1);
  const trans1 = new Int32Array(nStates).fill(-1);
  const accept = new Uint8Array(nStates);
  const id = (b: number, r: number): number => (b < m ? base[b]! + r : base[m]!);
  for (let b = 0; b < m; b++) {
    for (let r = 0; r <= clue[b]!; r++) {
      const s = id(b, r);
      // value 0: only between blocks, or exactly when a block completes.
      if (r === 0) trans0[s] = s;
      else if (r === clue[b]) trans0[s] = id(b + 1, 0);
      // value 1: start block b, or extend it while it is short.
      if (r === 0) trans1[s] = id(b, 1);
      else if (r < clue[b]!) trans1[s] = id(b, r + 1);
    }
  }
  // value 0 in the final state stays there; value 1 is impossible.
  trans0[id(m, 0)] = id(m, 0);
  accept[id(m, 0)] = 1;
  if (m > 0) accept[id(m - 1, clue[m - 1]!)] = 1;
  const mc = { nStates, start: 0, trans0, trans1, accept };
  machineCache.set(key, mc);
  return mc;
}

// ------------------------------------------------------------ exact line solving
// known: Int8Array of -1 (unknown), 0, 1. Returns forced values per cell
// (-1 still undetermined) or null on contradiction.
function solveLine(n: number, clue: number[], known: Int8Array): Int8Array | null {
  // Fast path: a fully known line is checked directly, no DP.
  let hasUnknown = false;
  for (let i = 0; i < n; i++) {
    if (known[i] === -1) {
      hasUnknown = true;
      break;
    }
  }
  if (!hasUnknown) {
    const runs: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (known[i] === 1) run++;
      else if (run > 0) {
        runs.push(run);
        run = 0;
      }
    }
    if (run > 0) runs.push(run);
    if (runs.length !== clue.length) return null;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return null;
    return known.slice();
  }
  const mc = buildMachine(clue);
  const S = mc.nStates;
  const fwd: Uint8Array[] = new Array(n + 1);
  const bwd: Uint8Array[] = new Array(n + 1);
  for (let i = 0; i <= n; i++) {
    fwd[i] = new Uint8Array(S);
    bwd[i] = new Uint8Array(S);
  }
  fwd[0]![mc.start] = 1;
  for (let i = 0; i < n; i++) {
    const cur = fwd[i]!;
    const nxt = fwd[i + 1]!;
    const k = known[i]!;
    for (let s = 0; s < S; s++) {
      if (!cur[s]) continue;
      if (k !== 1) {
        const t = mc.trans0[s]!;
        if (t >= 0) nxt[t] = 1;
      }
      if (k !== 0) {
        const t = mc.trans1[s]!;
        if (t >= 0) nxt[t] = 1;
      }
    }
  }
  for (let s = 0; s < S; s++) bwd[n]![s] = mc.accept[s]!;
  for (let i = n - 1; i >= 0; i--) {
    const cur = bwd[i]!;
    const nxt = bwd[i + 1]!;
    const k = known[i]!;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (k !== 1) {
        const t = mc.trans0[s]!;
        if (t >= 0 && nxt[t]) ok = 1;
      }
      if (!ok && k !== 0) {
        const t = mc.trans1[s]!;
        if (t >= 0 && nxt[t]) ok = 1;
      }
      cur[s] = ok;
    }
  }
  let reachable = false;
  for (let s = 0; s < S; s++) if (fwd[n]![s] && mc.accept[s]) reachable = true;
  if (!reachable) return null;
  const out = new Int8Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    let can0 = false;
    let can1 = false;
    const cur = fwd[i]!;
    const nxt = bwd[i + 1]!;
    for (let s = 0; s < S; s++) {
      if (!cur[s]) continue;
      const t0 = mc.trans0[s]!;
      if (t0 >= 0 && nxt[t0]) can0 = true;
      const t1 = mc.trans1[s]!;
      if (t1 >= 0 && nxt[t1]) can1 = true;
      if (can0 && can1) break;
    }
    if (!can0 && !can1) return null;
    if (can0 && !can1) out[i] = 0;
    else if (can1 && !can0) out[i] = 1;
  }
  return out;
}

// ------------------------------------------------------------ propagation
interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

// Propagate line solving over rows then columns until fixpoint.
// Returns false on contradiction. Mutates grid in place (-1/0/1).
function propagate(grid: Int8Array, p: Puzzle): boolean {
  const W = p.width;
  const H = p.height;
  const line = new Int8Array(Math.max(W, H));
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x]!;
      const solved = solveLine(W, p.rows[y]!, line);
      if (solved === null) return false;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === -1 && solved[x]! >= 0) {
          grid[y * W + x] = solved[x]!;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
      const solved = solveLine(H, p.cols[x]!, line);
      if (solved === null) return false;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === -1 && solved[y]! >= 0) {
          grid[y * W + x] = solved[y]!;
          changed = true;
        }
      }
    }
    if (!changed) return true;
  }
}

// ------------------------------------------------------------ probing DFS (exact)
// Fixed node budget (counted propagations), never wall-clock. Returns a
// solved grid, null when proven unsolvable, or ABORT when the budget runs out.
const ABORT = Symbol('abort');
let dfsNodes = 0;
let dfsBudget = 0;

function dfs(grid: Int8Array, p: Puzzle): Int8Array | null | typeof ABORT {
  if (++dfsNodes > dfsBudget) return ABORT;
  if (!propagate(grid, p)) return null;
  const W = p.width;
  const H = p.height;
  let idx = -1;
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === -1) {
      idx = i;
      break;
    }
  }
  if (idx === -1) return grid;
  for (const v of [1, 0]) {
    const next = grid.slice();
    next[idx] = v;
    const r = dfs(next, p);
    if (r !== null) return r;
  }
  return null;
}

// ------------------------------------------------------------ run-length line cost
// Cost of a full 0/1 line: pad the line's actual block lengths and the clue
// to equal length with zeros and sum the absolute differences. Zero exactly
// when the line satisfies its clue. A single flipped cell only forces its
// own row and column to be rescanned (O(W + H)), so annealing needs no DP
// tables and no rebuilds — every proposal is a couple of short scans.
function lineRunsCost(get: (i: number) => number, n: number, clue: number[]): number {
  let cost = 0;
  let ai = 0;
  let run = 0;
  for (let i = 0; i <= n; i++) {
    const v = i < n ? get(i) : 0;
    if (v === 1) run++;
    else if (run > 0) {
      const c = ai < clue.length ? clue[ai]! : 0;
      cost += run > c ? run - c : c - run;
      ai++;
      run = 0;
    }
  }
  for (let j = ai; j < clue.length; j++) cost += clue[j]!;
  return cost;
}

// ------------------------------------------------------------ simulated annealing
function anneal(
  start: Uint8Array,
  p: Puzzle,
  rng: () => number,
  iters: number,
): { grid: Uint8Array; cost: number } {
  const W = p.width;
  const H = p.height;
  const grid = start.slice();
  const rowCost = new Int32Array(H);
  const colCost = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    rowCost[y] = lineRunsCost((x) => grid[y * W + x]!, W, p.rows[y]!);
  }
  for (let x = 0; x < W; x++) {
    colCost[x] = lineRunsCost((y) => grid[y * W + x]!, H, p.cols[x]!);
  }
  let total = 0;
  for (let y = 0; y < H; y++) total += rowCost[y]!;
  for (let x = 0; x < W; x++) total += colCost[x]!;
  let best = grid.slice();
  let bestCost = total;
  const T0 = 4;
  const T1 = 0.05;
  const logRatio = Math.log(T1 / T0);
  for (let it = 0; it < iters; it++) {
    if (bestCost === 0) break;
    const T = T0 * Math.exp((logRatio * it) / iters);
    const y = Math.floor(rng() * H);
    const x = Math.floor(rng() * W);
    const idx = y * W + x;
    const v = 1 - grid[idx]!;
    const nr = lineRunsCost((xx) => (xx === x ? v : grid[y * W + xx]!), W, p.rows[y]!);
    const nc = lineRunsCost((yy) => (yy === y ? v : grid[yy * W + x]!), H, p.cols[x]!);
    const delta = nr - rowCost[y]! + (nc - colCost[x]!);
    if (delta <= 0 || rng() < Math.exp(-delta / T)) {
      grid[idx] = v;
      rowCost[y] = nr;
      colCost[x] = nc;
      total += delta;
      if (total < bestCost) {
        bestCost = total;
        best = grid.slice();
      }
    }
  }
  return { grid: best, cost: bestCost };
}

// ------------------------------------------------------------ per-puzzle solve
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]!));
  return { width: width!, height: height!, rows, cols };
}

function toRows(grid: Uint8Array, W: number, H: number): string[] {
  const out: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === 1 ? '#' : '.';
    out.push(row);
  }
  return out;
}

function solvePuzzle(text: string): string[] {
  const p = parsePuzzle(text);
  const W = p.width;
  const H = p.height;
  const maxDim = Math.max(W, H);
  const seed = fnv1a(text);

  // Tier budgets: fixed counts only, no wall-clock. The exact search is
  // only a lottery ticket past the small tier (probing never closed a
  // medium/large practice puzzle), so its budget there stays tiny.
  let budget: number;
  let saIters: number;
  let restarts: number;
  if (maxDim <= 30) {
    budget = 100000;
    saIters = 300000;
    restarts = 1;
  } else if (maxDim <= 50) {
    budget = 500;
    saIters = 3000000;
    restarts = 3;
  } else {
    budget = 200;
    saIters = 1500000;
    restarts = 1;
  }

  // Exact phase: propagation + probing DFS.
  dfsNodes = 0;
  dfsBudget = budget;
  const exact = dfs(new Int8Array(W * H).fill(-1), p);
  if (exact !== null && exact !== ABORT) return toRows(exact, W, H);

  // Annealing phase: start from the propagated grid, unknowns filled by
  // the seeded PRNG (same seed every run).
  const start = new Int8Array(W * H).fill(-1);
  propagate(start, p);
  const rngFill = mulberry32(seed ^ 0x51ed);
  const startFull = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    startFull[i] = start[i] === -1 ? (rngFill() < 0.5 ? 1 : 0) : start[i]!;
  }
  let bestGrid = startFull;
  let bestCost = Infinity;
  for (let r = 0; r < restarts; r++) {
    const rng = mulberry32((seed ^ Math.imul(r + 1, 0x9e3779b9)) >>> 0);
    const res = anneal(startFull, p, rng, saIters);
    if (res.cost < bestCost) {
      bestCost = res.cost;
      bestGrid = res.grid;
      if (bestCost === 0) break;
    }
  }
  return toRows(bestGrid, W, H);
}

// ------------------------------------------------------------ driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const rows = solvePuzzle(text);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
