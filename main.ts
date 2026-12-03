// Nonogram solver: exact line-solving + probing + DFS for small/mid puzzles,
// belief-propagation-guided Gibbs simulated annealing for large puzzles.
// Deterministic: fixed-seed PRNG, work budgets only (no wall clock, no randomness).
// Own implementation (standard algorithms written fresh).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// Deterministic xorshift32 PRNG.
function makeRng(seed) {
  let s = seed >>> 0;
  if (s === 0) s = 0x9e3779b9;
  return () => {
    s ^= (s << 13) >>> 0; s ^= s >>> 17; s ^= (s << 5) >>> 0;
    return (s >>> 0) / 4294967296;
  };
}

// ---------- puzzle parsing ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------- fast exact line solver + propagation ----------
class FastSolver {
  constructor(width, height, rows, cols) {
    this.W = width; this.H = height;
    this.rows = rows; this.cols = cols;
    this.N = width * height;
    this.grid = new Int8Array(this.N);
    this.maxL = Math.max(width, height);
    this.maxK = 0;
    for (const c of [...rows, ...cols]) this.maxK = Math.max(this.maxK, c.length);
    const L1 = this.maxL + 1, K1 = this.maxK + 1;
    this.fwd = new Uint8Array(K1 * L1);
    this.bwd = new Uint8Array(K1 * (this.maxL + 2));
    this.emptyBefore = new Int32Array(L1);
    this.filledBefore = new Int32Array(L1);
    this.canEmpty = new Uint8Array(this.maxL);
    this.fillMark = new Int32Array(L1);
    this.lineBuf = new Int8Array(this.maxL);
    this.lineOut = new Int8Array(this.maxL);
    this.rowDirty = new Uint8Array(height);
    this.colDirty = new Uint8Array(width);
    this.trail = [];
    this.work = 0;
  }
  solveLine(line, clue, out, L) {
    const k = clue.length;
    const W1 = L + 1, W2 = L + 2;
    for (let j = 1; j <= k; j++) this.fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) this.bwd[j * W2 + L] = 0;
    this.emptyBefore[0] = 0; this.filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => this.emptyBefore[b] - this.emptyBefore[a] === 0;
    const noFilled = (a, b) => this.filledBefore[b] - this.filledBefore[a] === 0;
    const fwd = this.fwd;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const bwd = this.bwd;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }
    for (let c = 0; c < L; c++) this.canEmpty[c] = 0;
    for (let i = 0; i <= L; i++) this.fillMark[i] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { this.canEmpty[c] = 1; break; }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        this.fillMark[s]++; this.fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillMark[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
  setCell(i, v) {
    const g = this.grid[i];
    if (g === UNKNOWN) { this.grid[i] = v; this.trail.push(i); return true; }
    return g === v;
  }
  propagate() {
    const { W, H, grid } = this;
    let work = 0;
    for (;;) {
      let more = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) { const v = grid[y * W + x]; this.lineBuf[x] = v; if (v === UNKNOWN) unknown++; }
        if (unknown === 0) continue;
        work++;
        if (!this.solveLine(this.lineBuf, this.rows[y], this.lineOut, W)) return { status: 'contradiction', work };
        for (let x = 0; x < W; x++) {
          if (this.lineOut[x] !== this.lineBuf[x]) {
            if (!this.setCell(y * W + x, this.lineOut[x])) return { status: 'contradiction', work };
            this.colDirty[x] = 1; more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) { const v = grid[y * W + x]; this.lineBuf[y] = v; if (v === UNKNOWN) unknown++; }
        if (unknown === 0) continue;
        work++;
        if (!this.solveLine(this.lineBuf, this.cols[x], this.lineOut, H)) return { status: 'contradiction', work };
        for (let y = 0; y < H; y++) {
          if (this.lineOut[y] !== this.lineBuf[y]) {
            if (!this.setCell(y * W + x, this.lineOut[y])) return { status: 'contradiction', work };
            this.rowDirty[y] = 1; more = true;
          }
        }
      }
      if (!more) break;
    }
    this.work += work;
    for (let i = 0; i < this.N; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
    return { status: 'solved', work };
  }
  markAllDirty() { this.rowDirty.fill(1); this.colDirty.fill(1); }
}

// ---------- exact solver: probing + DFS (work-budgeted, deterministic) ----------
function solveExact(puzzle, budget) {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const solver = new FastSolver(W, H, puzzle.rows, puzzle.cols);
  let work = 0, out = false;
  function settle(grid, dirty) {
    solver.grid.set(grid);
    solver.trail.length = 0;
    if (dirty) {
      solver.rowDirty.fill(0); solver.colDirty.fill(0);
      solver.rowDirty[dirty.row] = 1; solver.colDirty[dirty.col] = 1;
    } else solver.markAllDirty();
    const r = solver.propagate();
    work += r.work;
    if (work > budget) out = true;
    return { status: r.status, grid: solver.grid.slice() };
  }
  function trial(grid, cell, value) {
    const g = grid.slice(); g[cell] = value;
    return settle(g, { row: (cell / W) | 0, col: cell % W });
  }
  function probe(grid) {
    let r = settle(grid);
    if (r.status !== 'stuck' || out) return r;
    grid = r.grid;
    for (let moved = true; moved && !out;) {
      moved = false;
      for (let cell = 0; cell < N; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = trial(grid, cell, FILLED);
        if (a.status === 'solved') return a;
        if (out) return { status: 'stuck', grid };
        const b = trial(grid, cell, EMPTY);
        if (out) return { status: 'stuck', grid };
        if (b.status === 'solved' && a.status === 'contradiction') return b;
        if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', grid };
        let changed = false;
        if (a.status === 'contradiction') { grid = b.grid; changed = true; }
        else if (b.status === 'contradiction') { grid = a.grid; changed = true; }
        else {
          for (let i = 0; i < N; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
          }
          if (changed) {
            const rr = settle(grid);
            if (rr.status !== 'stuck') return rr;
            grid = rr.grid;
          }
        }
        if (changed) moved = true;
      }
    }
    return { status: 'stuck', grid };
  }
  function branchCell(grid) {
    let best = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }
  const solutions = [];
  (function visit(grid) {
    if (out || solutions.length >= 1) return;
    const r = probe(grid);
    if (out || r.status === 'contradiction') return;
    if (r.status === 'solved') { solutions.push(r.grid); return; }
    const cell = branchCell(r.grid);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g = r.grid.slice(); g[cell] = v;
      visit(g);
      if (out || solutions.length >= 1) return;
    }
  })(new Int8Array(N));
  return { solutions, work, complete: !out };
}

// ---------- belief propagation (line marginals, damped) ----------
function stateLayout(clue) {
  const k = clue.length;
  const off = new Int32Array(k + 2);
  let s = 0;
  for (let j = 0; j < k; j++) { off[j] = s; s += clue[j] + 1; }
  off[k] = s; s += 1; off[k + 1] = s;
  return { k, off, S: s, clue };
}
function lineMarginals(layout, wF, wE, L) {
  const { k, off, S, clue } = layout;
  const F = new Float64Array((L + 1) * S), B = new Float64Array((L + 1) * S);
  F[off[0]] = 1;
  for (let i = 0; i < L; i++) {
    const f0 = F.subarray(i * S, (i + 1) * S), f1 = F.subarray((i + 1) * S, (i + 2) * S);
    let sum = 0;
    for (let j = 0; j <= k; j++) {
      const bj = j < k ? clue[j] : 0;
      for (let r = 0; r <= bj; r++) {
        const v = f0[off[j] + r];
        if (!v) continue;
        if (r === 0) { f1[off[j]] += v * wE[i]; if (j < k) f1[off[j] + 1] += v * wF[i]; }
        else if (r < bj) f1[off[j] + r + 1] += v * wF[i];
        else f1[off[j + 1]] += v * wE[i];
      }
    }
    for (let s2 = 0; s2 < S; s2++) sum += f1[s2];
    if (!sum) return null;
    for (let s2 = 0; s2 < S; s2++) f1[s2] /= sum;
  }
  const es = [off[k]];
  if (k > 0) es.push(off[k - 1] + clue[k - 1]);
  for (const e of es) B[L * S + e] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const b0 = B.subarray((i + 1) * S, (i + 2) * S), b1 = B.subarray(i * S, (i + 1) * S);
    let sum = 0;
    for (let j = 0; j <= k; j++) {
      const bj = j < k ? clue[j] : 0;
      for (let r = 0; r <= bj; r++) {
        let v = 0;
        if (r === 0) v = wE[i] * b0[off[j]] + (j < k ? wF[i] * b0[off[j] + 1] : 0);
        else if (r < bj) v = wF[i] * b0[off[j] + r + 1];
        else v = wE[i] * b0[off[j + 1]];
        b1[off[j] + r] = v; sum += v;
      }
    }
    if (!sum) return null;
    for (let s2 = 0; s2 < S; s2++) b1[s2] /= sum;
  }
  const marg = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    const f0 = F.subarray(i * S, (i + 1) * S), b1 = B.subarray((i + 1) * S, (i + 2) * S);
    let nF = 0, nE = 0;
    for (let j = 0; j <= k; j++) {
      const bj = j < k ? clue[j] : 0;
      for (let r = 0; r <= bj; r++) {
        const fv = f0[off[j] + r];
        if (!fv) continue;
        if (r === 0) { nE += fv * wE[i] * b1[off[j]]; if (j < k) nF += fv * wF[i] * b1[off[j] + 1]; }
        else if (r < bj) nF += fv * wF[i] * b1[off[j] + r + 1];
        else nE += fv * wE[i] * b1[off[j + 1]];
      }
    }
    const t = nF + nE;
    marg[i] = t > 0 ? nF / t : 0.5;
  }
  return { marg };
}
function bpBeliefs(p, sweeps, damp) {
  const { width: W, height: H, rows, cols } = p;
  const lR = rows.map(stateLayout), lC = cols.map(stateLayout);
  let rM = new Float64Array(W * H).fill(0.5), cM = new Float64Array(W * H).fill(0.5);
  const wF = new Float64Array(Math.max(W, H)), wE = new Float64Array(Math.max(W, H));
  for (let sw = 0; sw < sweeps; sw++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { wF[x] = cM[y * W + x]; wE[x] = 1 - cM[y * W + x]; }
      const r = lineMarginals(lR[y], wF, wE, W);
      if (!r) return null;
      for (let x = 0; x < W; x++) rM[y * W + x] = damp * rM[y * W + x] + (1 - damp) * r.marg[x];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { wF[y] = rM[y * W + x]; wE[y] = 1 - rM[y * W + x]; }
      const r = lineMarginals(lC[x], wF, wE, H);
      if (!r) return null;
      for (let y = 0; y < H; y++) cM[y * W + x] = damp * cM[y * W + x] + (1 - damp) * r.marg[y];
    }
  }
  const b = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const n = rM[i] * cM[i], d = n + (1 - rM[i]) * (1 - cM[i]);
    b[i] = d > 0 ? n / d : 0.5;
  }
  return b;
}

// ---------- min-flips line cost (soft DP, prefix sums) ----------
function lineCost(line, clue) {
  const L = line.length, k = clue.length, INF = 1e9, Wd = L + 1;
  const prefF = new Int32Array(Wd);
  for (let i = 0; i < L; i++) prefF[i + 1] = prefF[i] + (line[i] === 1 ? 1 : 0);
  const dp = new Float64Array((k + 1) * Wd).fill(INF);
  for (let i = 0; i <= L; i++) dp[i] = prefF[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * Wd, prev = (j - 1) * Wd;
    for (let i = 1; i <= L; i++) {
      let best = dp[base + i - 1] + (line[i - 1] === 1 ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        const blockCost = len - (prefF[i] - prefF[s]);
        let pc;
        if (j === 1) pc = dp[s];
        else if (s >= 1) pc = dp[prev + s - 1] + (line[s - 1] === 1 ? 1 : 0);
        else pc = INF;
        if (pc < INF && pc + blockCost < best) best = pc + blockCost;
      }
      dp[base + i] = best;
    }
  }
  return dp[k * Wd + L];
}

// ---------- sample a line pattern satisfying the clue, weighted by per-cell weights ----------
function sampleLinePattern(clue, wF, wE, rnd) {
  const L = wF.length, k = clue.length, Wd = L + 1;
  const F = new Float64Array((k + 1) * Wd);
  F[0] = 1;
  for (let i = 1; i <= L; i++) F[i] = F[i - 1] * wE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * Wd, prev = (j - 1) * Wd;
    for (let i = 1; i <= L; i++) {
      let v = F[base + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        let prod = 1;
        for (let t = s; t < i; t++) prod *= wF[t];
        let pc;
        if (j === 1) pc = F[s];
        else if (s >= 1) pc = F[prev + s - 1] * wE[s - 1];
        else pc = 0;
        v += pc * prod;
      }
      F[base + i] = v;
    }
  }
  const pat = new Int8Array(L);
  let j = k, i = L;
  while (j > 0 && i > 0) {
    const base = j * Wd, prev = (j - 1) * Wd, len = clue[j - 1];
    const wEmpty = F[base + i - 1] * wE[i - 1];
    let wBlock = 0;
    const s = i - len;
    if (s >= 0) {
      let prod = 1;
      for (let t = s; t < i; t++) prod *= wF[t];
      let pc;
      if (j === 1) pc = F[s];
      else if (s >= 1) pc = F[prev + s - 1] * wE[s - 1];
      else pc = 0;
      wBlock = pc * prod;
    }
    const tot = wEmpty + wBlock;
    if (tot <= 0) { i--; continue; }
    if (rnd() * tot < wEmpty) i--;
    else {
      for (let t = s; t < i; t++) pat[t] = 1;
      i = j === 1 ? s : s - 1;
      j--;
    }
  }
  return pat;
}

// ---------- Gibbs simulated annealing for large puzzles (deterministic) ----------
// Line-resample moves weighted by BP beliefs; Metropolis acceptance on true min-flips cost.
function solveGibbs(p, belief, iters, rnd) {
  const { width: W, height: H, rows, cols } = p;
  const grid = new Int8Array(W * H);
  for (let i = 0; i < grid.length; i++) grid[i] = belief[i] >= 0.5 ? 1 : 2;
  const rowCost = new Float64Array(H), colCost = new Float64Array(W);
  const buf = new Int8Array(Math.max(W, H));
  const rowC = (y) => { for (let x = 0; x < W; x++) buf[x] = grid[y * W + x]; return lineCost(buf.subarray(0, W), rows[y]); };
  const colC = (x) => { for (let y = 0; y < H; y++) buf[y] = grid[y * W + x]; return lineCost(buf.subarray(0, H), cols[x]); };
  let total = 0;
  for (let y = 0; y < H; y++) { rowCost[y] = rowC(y); total += rowCost[y]; }
  for (let x = 0; x < W; x++) { colCost[x] = colC(x); total += colCost[x]; }
  const wF = new Float64Array(Math.max(W, H)), wE = new Float64Array(Math.max(W, H));
  let best = total, bestGrid = grid.slice();
  const T0 = 3.0, T1 = 0.05;
  for (let it = 0; it < iters; it++) {
    const T = T0 * Math.pow(T1 / T0, it / iters);
    if (rnd() < 0.5) {
      const y = (rnd() * H) | 0;
      for (let x = 0; x < W; x++) { const b = Math.min(0.999, Math.max(0.001, belief[y * W + x])); wF[x] = b; wE[x] = 1 - b; }
      const pat = sampleLinePattern(rows[y], wF.subarray(0, W), wE.subarray(0, W), rnd);
      let oldPerp = rowCost[y], newPerp = 0;
      const changed = [];
      for (let x = 0; x < W; x++) { const nv = pat[x] ? 1 : 2; if (grid[y * W + x] !== nv) { changed.push(x); oldPerp += colCost[x]; } }
      if (changed.length === 0) continue;
      const saved = changed.map((x) => grid[y * W + x]);
      for (let k2 = 0; k2 < changed.length; k2++) grid[y * W + changed[k2]] = pat[changed[k2]] ? 1 : 2;
      for (const x of changed) newPerp += colC(x);
      const dCost = newPerp - oldPerp;
      if (dCost <= 0 || rnd() < Math.exp(-dCost / T)) {
        rowCost[y] = 0; total += dCost;
        for (const x of changed) colCost[x] = colC(x);
        if (total < best) { best = total; bestGrid = grid.slice(); if (best === 0) break; }
      } else {
        for (let k2 = 0; k2 < changed.length; k2++) grid[y * W + changed[k2]] = saved[k2];
      }
    } else {
      const x = (rnd() * W) | 0;
      for (let y = 0; y < H; y++) { const b = Math.min(0.999, Math.max(0.001, belief[y * W + x])); wF[y] = b; wE[y] = 1 - b; }
      const pat = sampleLinePattern(cols[x], wF.subarray(0, H), wE.subarray(0, H), rnd);
      let oldPerp = colCost[x], newPerp = 0;
      const changed = [];
      for (let y = 0; y < H; y++) { const nv = pat[y] ? 1 : 2; if (grid[y * W + x] !== nv) { changed.push(y); oldPerp += rowCost[y]; } }
      if (changed.length === 0) continue;
      const saved = changed.map((y) => grid[y * W + x]);
      for (let k2 = 0; k2 < changed.length; k2++) grid[changed[k2] * W + x] = pat[changed[k2]] ? 1 : 2;
      for (const y of changed) newPerp += rowC(y);
      const dCost = newPerp - oldPerp;
      if (dCost <= 0 || rnd() < Math.exp(-dCost / T)) {
        colCost[x] = 0; total += dCost;
        for (const y of changed) rowCost[y] = rowC(y);
        if (total < best) { best = total; bestGrid = grid.slice(); if (best === 0) break; }
      } else {
        for (let k2 = 0; k2 < changed.length; k2++) grid[changed[k2] * W + x] = saved[k2];
      }
    }
  }
  return { grid: bestGrid, cost: best };
}

// ---------- driver ----------
const EXACT_BUDGET = 400000; // work (line solves) for the exact solver on small/mid puzzles
const GIBBS_ITERS = 10000; // line-resample moves per large puzzle
const BIG_DIM = 50; // max side above this -> Gibbs-SA instead of exact

for (const [idx, id] of readdirSync(I).sort().entries()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { width: W, height: H } = p;
  let outGrid;
  if (Math.max(W, H) <= BIG_DIM) {
    const r = solveExact(p, EXACT_BUDGET);
    if (r.solutions.length > 0) {
      outGrid = r.solutions[0];
    } else {
      // Exact solver exhausted its budget: fall back to Gibbs-SA best effort.
      const belief = bpBeliefs(p, 8, 0.5) ?? new Float64Array(W * H).fill(0.5);
      const rnd = makeRng(0x12345678 + idx * 0x9e3779b9);
      outGrid = solveGibbs(p, belief, GIBBS_ITERS, rnd).grid;
    }
  } else {
    const belief = bpBeliefs(p, 8, 0.5) ?? new Float64Array(W * H).fill(0.5);
    const rnd = makeRng(0x12345678 + idx * 0x9e3779b9);
    outGrid = solveGibbs(p, belief, GIBBS_ITERS, rnd).grid;
  }
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += outGrid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
