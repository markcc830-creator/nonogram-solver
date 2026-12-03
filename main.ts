// Nonogram solver: exact line solving (forward/backward DP) to a fixpoint,
// full probing at the root for medium puzzles, and depth-first search that
// branches on the most constrained line's placements (or a single cell).
// Deterministic: every budget is a fixed count of nodes/trials, never the
// wall clock, and there is no randomness. No dependencies, Node built-ins only.
//
// Input:  /input/<id>/puzzle.txt  (MAKEFUN_INPUT_DIR for local runs)
// Output: /output/<id>/solution.txt, one line per row, '#' filled / '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
type Puzzle = { W: number; H: number; rows: Clue[]; cols: Clue[] };
type Status = 'solved' | 'stuck' | 'contradiction';

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W: W!, H: H!, rows: lines.slice(1, 1 + H!).map(clue), cols: lines.slice(1 + H!, 1 + H! + W!).map(clue) };
}

class Solver {
  W: number; H: number; rows: Clue[]; cols: Clue[];
  nodeLimit: number; probeBudget: number;
  nodes: number; aborted: boolean; probeTrials: number;
  maxL: number; maxK: number;
  fwd: Uint8Array; bwd: Uint8Array;
  prefF: Int32Array; prefE: Int32Array;
  lineBuf: Int8Array; outBuf: Int8Array; fillMark: Int32Array;
  rowDirty: Uint8Array; colDirty: Uint8Array;

  constructor(p: Puzzle, nodeLimit: number, probeBudget = 0) {
    this.W = p.W; this.H = p.H; this.rows = p.rows; this.cols = p.cols;
    this.nodeLimit = nodeLimit;
    this.nodes = 0; this.aborted = false;
    this.probeBudget = probeBudget; this.probeTrials = 0;
    this.maxL = Math.max(p.W, p.H);
    this.maxK = 0;
    for (const c of [...p.rows, ...p.cols]) this.maxK = Math.max(this.maxK, c.length);
    this.fwd = new Uint8Array((this.maxK + 1) * (this.maxL + 1));
    this.bwd = new Uint8Array((this.maxK + 1) * (this.maxL + 1));
    this.prefF = new Int32Array(this.maxL + 1);
    this.prefE = new Int32Array(this.maxL + 1);
    this.lineBuf = new Int8Array(this.maxL);
    this.outBuf = new Int8Array(this.maxL);
    this.fillMark = new Int32Array(this.maxL + 1);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
  }

  // Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue`
  // its block lengths. Writes every cell all consistent placements agree on
  // into `out` (other cells stay UNKNOWN). False = no placement fits.
  lineSolve(line: Int8Array, clue: Clue, out: Int8Array): boolean {
    const L = line.length, k = clue.length;
    if ((k + 1) * (L + 1) > this.fwd.length) {
      this.fwd = new Uint8Array((k + 1) * (L + 1));
      this.bwd = new Uint8Array((k + 1) * (L + 1));
    }
    const W1 = L + 1;
    const fwd = this.fwd, bwd = this.bwd;
    const prefF = this.prefF, prefE = this.prefE;
    prefF[0] = 0; prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    // fwd[j][i]: blocks 0..j-1 fit in [0,i)
    for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1, prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && prefE[i] - prefE[s] === 0) {
            if (j === 1) { if (fwd[s]) ok = 1; }
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + L]) return false;
    // bwd[j][i]: blocks j..k-1 fit in [i,L)
    for (let i = 0; i <= L; i++) bwd[k * W1 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1, next = (j + 1) * W1;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        else {
          const e = i + len;
          if (e <= L && prefE[e] - prefE[i] === 0) {
            if (j === k - 1) { if (bwd[k * W1 + e]) ok = 1; }
            else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    const fillMark = this.fillMark;
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (prefE[s + len] - prefE[s] !== 0) continue;
        let left: boolean;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right: boolean;
        if (j === k - 1) right = bwd[k * W1 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W1 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++; fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const canF = run > 0;
      let canE = false;
      if (line[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * W1 + c] && bwd[j * W1 + c + 1]) { canE = true; break; }
        }
      }
      if (!canF && !canE) return false;
      out[c] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
    }
    return true;
  }

  // Line solving to a fixpoint, re-solving only dirty lines (and lines
  // dirtied by changes). rD/cD are dirty flags; null means all dirty.
  propagate(g: Int8Array, rD: Uint8Array | null = null, cD: Uint8Array | null = null): Status {
    const { W, H } = this;
    const rowDirty = this.rowDirty, colDirty = this.colDirty;
    if (rD) rowDirty.set(rD); else rowDirty.fill(1);
    if (cD) colDirty.set(cD); else colDirty.fill(1);
    const lb = this.lineBuf, ob = this.outBuf;
    for (;;) {
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { lb[x] = g[y * W + x]!; if (lb[x] === UNKNOWN) unk++; }
        if (unk === 0) continue;
        if (!this.lineSolve(lb.subarray(0, W), this.rows[y]!, ob.subarray(0, W))) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (ob[x] !== lb[x]) { g[y * W + x] = ob[x]!; colDirty[x] = 1; }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { lb[y] = g[y * W + x]!; if (lb[y] === UNKNOWN) unk++; }
        if (unk === 0) continue;
        if (!this.lineSolve(lb.subarray(0, H), this.cols[x]!, ob.subarray(0, H))) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (ob[y] !== lb[y]) { g[y * W + x] = ob[y]!; rowDirty[y] = 1; }
        }
      }
      let still = false;
      for (let y = 0; y < H; y++) if (rowDirty[y]) { still = true; break; }
      if (!still) for (let x = 0; x < W; x++) if (colDirty[x]) { still = true; break; }
      if (!still) break;
    }
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return 'stuck';
    return this.verify(g) ? 'solved' : 'contradiction';
  }

  // One cell set on a copy, propagated from that cell's row and column.
  trial(g: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g2 = g.slice();
    g2[cell] = value;
    const rD = new Uint8Array(this.H), cD = new Uint8Array(this.W);
    rD[(cell / this.W) | 0] = 1; cD[cell % this.W] = 1;
    const st = this.propagate(g2, rD, cD);
    return { grid: g2, status: st };
  }

  // Probing: every unknown cell tried both ways; a value that contradicts is
  // ruled out, cells both trials agree on are set. Bounded by a fixed
  // number of trials, never by time.
  probe(g: Int8Array, trialBudget: number): { status: Status; trials: number } {
    let trials = 0;
    for (;;) {
      const st = this.propagate(g);
      if (st !== 'stuck') return { status: st, trials };
      let moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== UNKNOWN) continue;
        if (trials >= trialBudget) return { status: 'stuck', trials };
        const a = this.trial(g, cell, FILLED); trials++;
        if (a.status === 'solved') { g.set(a.grid); return { status: 'solved', trials }; }
        if (trials >= trialBudget) return { status: 'stuck', trials };
        const b = this.trial(g, cell, EMPTY); trials++;
        if (b.status === 'solved' && a.status === 'contradiction') { g.set(b.grid); return { status: 'solved', trials }; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', trials };
        let changed = false;
        if (a.status === 'contradiction') { g.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { g.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < g.length; i++) {
            if (g[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { g[i] = a.grid[i]!; changed = true; }
          }
          if (changed) {
            const r = this.propagate(g);
            if (r !== 'stuck') return { status: r, trials };
          }
        }
        if (changed) moved = true;
      }
      if (!moved) return { status: 'stuck', trials };
    }
  }

  verify(g: Int8Array): boolean {
    const { W, H } = this;
    const same = (a: number[], b: Clue): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells: Int8Array | number[]): number[] => {
      const out: number[] = []; let run = 0;
      for (const c of cells) { if (c === FILLED) run++; else if (run) { out.push(run); run = 0; } }
      if (run) out.push(run);
      return out;
    };
    for (let y = 0; y < H; y++) if (!same(clueOf(g.subarray(y * W, (y + 1) * W)), this.rows[y]!)) return false;
    for (let x = 0; x < W; x++) {
      const col: number[] = []; for (let y = 0; y < H; y++) col.push(g[y * W + x]!);
      if (!same(clueOf(col), this.cols[x]!)) return false;
    }
    return true;
  }

  // Number of placements of a line consistent with its state, capped at cap+1.
  countPlacements(line: Int8Array, clue: Clue, cap: number): number {
    const L = line.length, k = clue.length;
    const W1 = L + 1;
    const dp = new Int32Array((k + 1) * W1);
    const prefF = new Int32Array(L + 1), prefE = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const add = (a: number, b: number): number => { const s = a + b; return s > cap ? cap + 1 : s; };
    for (let i = 0; i <= L; i++) dp[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v = add(v, dp[base + i - 1]!);
        const s = i - len;
        if (s >= 0 && prefE[i]! - prefE[s]! === 0) {
          if (j === 1) v = add(v, dp[s]!);
          else if (s >= 1 && line[s - 1] !== FILLED) v = add(v, dp[prev + s - 1]!);
        }
        dp[base + i] = v;
      }
    }
    return dp[k * W1 + L]!;
  }

  // All placements of a line consistent with its state (caller keeps the
  // count small). Each placement is a full line of FILLED/EMPTY cells.
  enumPlacements(line: Int8Array, clue: Clue, out: Int8Array[]): void {
    const L = line.length, k = clue.length;
    const cur = new Int8Array(L).fill(EMPTY);
    const rec = (j: number, pos: number): void => {
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
        out.push(cur.slice());
        return;
      }
      const len = clue[j]!;
      let rest = 0;
      for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
      for (let s = pos; s + len + rest <= L; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
        if (!ok) break;
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        if (j < k - 1 && line[s + len] === FILLED) continue;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        rec(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      }
    };
    rec(0, 0);
  }

  // Branch line: among the eight lines with the fewest unknown cells, the
  // one with the fewest placements. Returns placements to try, or null for
  // a single-cell branch, or null (no branch) when the grid is settled.
  chooseBranch(g: Int8Array): { isRow: boolean; idx: number; placements: Int8Array[] | null } | null {
    const { W, H } = this;
    const CAP = 64;
    const cands: { isRow: boolean; idx: number; unk: number; len: number }[] = [];
    const line = new Int8Array(this.maxL);
    const consider = (isRow: boolean, idx: number, len: number): void => {
      let unk = 0;
      for (let i = 0; i < len; i++) {
        const v = isRow ? g[idx * W + i]! : g[i * W + idx]!;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0) return;
      cands.push({ isRow, idx, unk, len });
    };
    for (let y = 0; y < H; y++) consider(true, y, W);
    for (let x = 0; x < W; x++) consider(false, x, H);
    if (cands.length === 0) return null;
    cands.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    const short = cands.slice(0, 8);
    let best = short[0]!, bestN = Infinity;
    for (const c of short) {
      for (let i = 0; i < c.len; i++) line[i] = c.isRow ? g[c.idx * W + i]! : g[i * W + c.idx]!;
      const clue = c.isRow ? this.rows[c.idx]! : this.cols[c.idx]!;
      const n = this.countPlacements(line.subarray(0, c.len), clue, CAP);
      if (n < bestN) { bestN = n; best = c; if (n <= 2) break; }
    }
    const { isRow, idx, len } = best;
    for (let i = 0; i < len; i++) line[i] = isRow ? g[idx * W + i]! : g[i * W + idx]!;
    const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
    if (bestN >= 2 && bestN <= CAP) {
      const pls: Int8Array[] = [];
      this.enumPlacements(line.subarray(0, len), clue, pls);
      if (pls.length === bestN) return { isRow, idx, placements: pls };
    }
    return { isRow, idx, placements: null };
  }

  dfs(g: Int8Array, depth: number, settled = false): boolean {
    if (this.aborted) return false;
    this.nodes++;
    if (this.nodes > this.nodeLimit) { this.aborted = true; return false; }
    let st: Status;
    if (settled) st = 'stuck';
    else if (depth === 0 && this.probeBudget > 0) {
      const pr = this.probe(g, this.probeBudget);
      this.probeTrials += pr.trials;
      st = pr.status;
    } else {
      st = this.propagate(g);
    }
    if (st === 'solved') return true;
    if (st === 'contradiction') return false;
    const br = this.chooseBranch(g);
    if (!br) return false;
    const { W } = this;
    if (br.placements) {
      for (const pl of br.placements) {
        const g2 = g.slice();
        const rD = new Uint8Array(this.H), cD = new Uint8Array(this.W);
        if (br.isRow) {
          for (let x = 0; x < W; x++) g2[br.idx * W + x] = pl[x]!;
          cD.fill(1);
        } else {
          for (let y = 0; y < this.H; y++) g2[y * W + br.idx] = pl[y]!;
          rD.fill(1);
        }
        const s2 = this.propagate(g2, rD, cD);
        if (s2 === 'solved') { g.set(g2); return true; }
        if (s2 === 'contradiction') continue;
        if (this.dfs(g2, depth + 1, true)) { g.set(g2); return true; }
        if (this.aborted) return false;
      }
      return false;
    }
    // Single-cell branch: first unknown cell of the chosen line, filled first.
    let cell = -1;
    if (br.isRow) {
      for (let x = 0; x < W; x++) if (g[br.idx * W + x] === UNKNOWN) { cell = br.idx * W + x; break; }
    } else {
      for (let y = 0; y < this.H; y++) if (g[y * W + br.idx] === UNKNOWN) { cell = y * W + br.idx; break; }
    }
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice(); g2[cell] = v;
      const rD = new Uint8Array(this.H), cD = new Uint8Array(this.W);
      rD[(cell / W) | 0] = 1; cD[cell % W] = 1;
      const s2 = this.propagate(g2, rD, cD);
      if (s2 === 'solved') { g.set(g2); return true; }
      if (s2 === 'contradiction') continue;
      if (this.dfs(g2, depth + 1, true)) { g.set(g2); return true; }
      if (this.aborted) return false;
    }
    return false;
  }

  solve(): { grid: Int8Array; solved: boolean; nodes: number; aborted: boolean } {
    const g = new Int8Array(this.W * this.H);
    const ok = this.dfs(g, 0);
    return { grid: g, solved: ok, nodes: this.nodes, aborted: this.aborted };
  }
}

// Budgets are fixed work counts, sized by puzzle area, never by time:
// small puzzles get a generous node cap, medium ones probing + search,
// large ones a small cap so the whole set stays well inside the 60 s wall.
function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean } {
  const area = p.W * p.H;
  const phaseA = new Solver(p, area < 800 ? 8000 : area <= 2200 ? 1500 : 300, 0);
  const rA = phaseA.solve();
  if (rA.solved) return { grid: rA.grid, solved: true };
  if (area <= 2200) {
    const phaseB = new Solver(p, 8000, 30000);
    const rB = phaseB.solve();
    if (rB.solved) return { grid: rB.grid, solved: true };
    return { grid: rB.grid, solved: false };
  }
  return { grid: rA.grid, solved: false };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let out: string;
  try {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { grid } = solvePuzzle(p);
    const rows: string[] = [];
    for (let y = 0; y < p.H; y++) {
      let row = '';
      for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === FILLED ? '#' : '.';
      rows.push(row);
    }
    out = rows.join('\n') + '\n';
  } catch {
    out = '';
    // Fall back to an all-empty grid of the right size if the puzzle parses.
    try {
      const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').split('\n');
      const [W, H] = lines[0]!.split(' ').map(Number);
      out = Array.from({ length: H! }, () => '.'.repeat(W!)).join('\n') + '\n';
    } catch { out = ''; }
  }
  if (out) {
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out);
  }
}
