// Nonogram solver: DP line solving (exact intersection of all feasible
// placements per row/column, iterated to a fixpoint) plus deterministic
// depth-first search that branches on the line with the fewest feasible
// placements. Work is budgeted by a node count, never by the clock, so two
// executions write byte-identical outputs. Written from scratch for this
// competition; no code is copied from any other solver.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Per-puzzle search-node cap by size tier. Propagation-only work is not
// counted; each DFS node costs one propagation round. Budgets are by node
// count, never by the clock, so two executions write identical outputs.
// Small puzzles solve in a handful of nodes; medium ones get a real shot;
// the 60-70 tier is far beyond this search in 60 s, so it gets a token cap
// and the wall stays safe.
function nodeCap(area: number): number {
  if (area <= 800) return 300;
  if (area <= 2200) return 2000;
  return 200;
}

// Reused scratch buffers (single-threaded; every user reads them before the
// next call overwrites them). Sizes cover lines up to ~100 cells / 50 blocks.
const SCR = {
  F: new Uint8Array(8192),
  B: new Uint8Array(8192),
  C: new Float64Array(8192),
  P: new Float64Array(8192),
  S: new Float64Array(8192),
  bad: new Int32Array(256),
  out: new Int8Array(256),
  line: new Int8Array(256),
};

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const raw = text.split('\n');
  if (raw.length > 0 && raw[raw.length - 1] === '') raw.pop();
  const [w, h] = raw[0]!.trim().split(/\s+/).map(Number);
  const clue = (line: string | undefined): number[] => {
    if (line === undefined) return [];
    const parts = line.trim().split(/\s+/).filter((s) => s !== '');
    if (parts.length === 1 && parts[0] === '0') return [];
    return parts.map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < h!; r++) rows.push(clue(raw[1 + r]));
  const cols: number[][] = [];
  for (let c = 0; c < w!; c++) cols.push(clue(raw[1 + h! + c]));
  return { w: w!, h: h!, rows, cols };
}

// ---- line analysis -------------------------------------------------------
// vals: -1 unknown, 0 empty, 1 filled. blocks: block lengths.
// Returns null on contradiction, else an array with -1/0/1 per cell giving
// the cells fixed by intersecting all feasible placements.
function lineSolve(vals: Int8Array, blocks: number[]): Int8Array | null {
  const n = vals.length;
  const m = blocks.length;
  const W = m + 1;
  // prefix count of known-empty cells, for O(1) block-fit tests.
  const bad = SCR.bad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (vals[i] === 0 ? 1 : 0);
  const canBlock = (k: number, s: number): boolean => {
    const L = blocks[k]!;
    if (s + L > n) return false;
    if (bad[s + L] - bad[s] > 0) return false;
    if (s > 0 && vals[s - 1] === 1) return false;
    if (s + L < n && vals[s + L] === 1) return false;
    return true;
  };
  // F[i][k]: first i cells host the first k blocks.
  const F = SCR.F;
  F.fill(0, 0, W);
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i * W] = vals[i - 1] !== 1 && F[(i - 1) * W] === 1 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    for (let k = 1; k <= m; k++) {
      let ok = 0;
      if (vals[i - 1] !== 1 && F[(i - 1) * W + k] === 1) ok = 1;
      else {
        const L = blocks[k - 1]!;
        const s = i - L;
        if (s >= 0 && canBlock(k - 1, s)) {
          if (s === 0) ok = k - 1 === 0 ? 1 : 0;
          else if (F[(s - 1) * W + (k - 1)] === 1) ok = 1;
        }
      }
      F[i * W + k] = ok;
    }
  }
  if (F[n * W + m] !== 1) return null;
  // B[i][k]: cells from i on host blocks k..m-1.
  const B = SCR.B;
  B.fill(0, n * W, n * W + W);
  B[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    B[i * W + m] = vals[i] !== 1 && B[(i + 1) * W + m] === 1 ? 1 : 0;
    for (let k = 0; k < m; k++) {
      let ok = 0;
      if (vals[i] !== 1 && B[(i + 1) * W + k] === 1) ok = 1;
      else {
        const L = blocks[k]!;
        if (canBlock(k, i)) {
          const e = i + L;
          if (e === n) ok = k + 1 === m ? 1 : 0;
          else if (B[(e + 1) * W + (k + 1)] === 1) ok = 1;
        }
      }
      B[i * W + k] = ok;
    }
  }
  const out = SCR.out.subarray(0, n);
  out.fill(-1);
  for (let p = 0; p < n; p++) {
    let canEmpty = 0;
    if (vals[p] !== 1) {
      for (let k = 0; k <= m; k++) {
        if (F[p * W + k] === 1 && B[(p + 1) * W + k] === 1) { canEmpty = 1; break; }
      }
    }
    let canFill = 0;
    if (vals[p] !== 0) {
      outer: for (let k = 0; k < m; k++) {
        const L = blocks[k]!;
        const sMin = Math.max(0, p - L + 1);
        const sMax = Math.min(p, n - L);
        for (let s = sMin; s <= sMax; s++) {
          if (!canBlock(k, s)) continue;
          const pre = s === 0 ? k === 0 : F[(s - 1) * W + k] === 1;
          if (!pre) continue;
          const e = s + L;
          const suf = e === n ? k + 1 === m : B[(e + 1) * W + (k + 1)] === 1;
          if (suf) { canFill = 1; break outer; }
        }
      }
    }
    if (!canEmpty && !canFill) return null;
    if (canFill && !canEmpty) out[p] = 1;
    else if (canEmpty && !canFill) out[p] = 0;
  }
  return out;
}

// Feasible start positions per block for one line (a start is feasible when
// some full placement puts the block there). Returns null when infeasible.
function lineBlockStarts(vals: Int8Array, blocks: number[]): number[][] | null {
  const n = vals.length;
  const m = blocks.length;
  const W = m + 1;
  const CAP = 1e15;
  const bad = SCR.bad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (vals[i] === 0 ? 1 : 0);
  const canBlock = (k: number, s: number): boolean => {
    const L = blocks[k]!;
    if (s + L > n) return false;
    if (bad[s + L] - bad[s] > 0) return false;
    if (s > 0 && vals[s - 1] === 1) return false;
    if (s + L < n && vals[s + L] === 1) return false;
    return true;
  };
  const P = SCR.P;
  P.fill(0, 0, W);
  P[0] = 1;
  for (let i = 1; i <= n; i++) P[i * W] = vals[i - 1] !== 1 ? P[(i - 1) * W] : 0;
  for (let i = 1; i <= n; i++) {
    for (let k = 1; k <= m; k++) {
      let v = vals[i - 1] !== 1 ? P[(i - 1) * W + k] : 0;
      const L = blocks[k - 1]!;
      const s = i - L;
      if (s >= 0 && canBlock(k - 1, s)) {
        v += s === 0 ? (k - 1 === 0 ? 1 : 0) : P[(s - 1) * W + (k - 1)];
      }
      P[i * W + k] = v >= CAP ? CAP : v;
    }
  }
  if (P[n * W + m] === 0) return null;
  const S = SCR.S;
  S.fill(0, n * W, n * W + W);
  S[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    S[i * W + m] = vals[i] !== 1 ? S[(i + 1) * W + m] : 0;
    for (let k = 0; k < m; k++) {
      let v = vals[i] !== 1 ? S[(i + 1) * W + k] : 0;
      const L = blocks[k]!;
      if (canBlock(k, i)) {
        const e = i + L;
        v += e === n ? (k + 1 === m ? 1 : 0) : S[(e + 1) * W + (k + 1)];
      }
      S[i * W + k] = v >= CAP ? CAP : v;
    }
  }
  const starts: number[][] = [];
  for (let k = 0; k < m; k++) {
    const L = blocks[k]!;
    const list: number[] = [];
    for (let s = 0; s + L <= n; s++) {
      if (!canBlock(k, s)) continue;
      const pre = s === 0 ? (k === 0 ? 1 : 0) : P[(s - 1) * W + k];
      if (pre === 0) continue;
      const e = s + L;
      const suf = e === n ? (k + 1 === m ? 1 : 0) : S[(e + 1) * W + (k + 1)];
      if (suf === 0) continue;
      list.push(s);
    }
    starts.push(list);
  }
  return starts;
}

// Placement count for a line, capped (saturating) at cap.
function countPlacements(vals: Int8Array, blocks: number[], cap: number): number {
  const n = vals.length;
  const m = blocks.length;
  const W = m + 1;
  const bad = SCR.bad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (vals[i] === 0 ? 1 : 0);
  const canBlock = (k: number, s: number): boolean => {
    const L = blocks[k]!;
    if (s + L > n) return false;
    if (bad[s + L] - bad[s] > 0) return false;
    if (s > 0 && vals[s - 1] === 1) return false;
    if (s + L < n && vals[s + L] === 1) return false;
    return true;
  };
  const C = SCR.C;
  C.fill(0, 0, W);
  C[0] = 1;
  for (let i = 1; i <= n; i++) C[i * W] = vals[i - 1] !== 1 ? C[(i - 1) * W] : 0;
  for (let i = 1; i <= n; i++) {
    for (let k = 1; k <= m; k++) {
      let v = vals[i - 1] !== 1 ? C[(i - 1) * W + k] : 0;
      const L = blocks[k - 1]!;
      const s = i - L;
      if (s >= 0 && canBlock(k - 1, s)) {
        v += s === 0 ? (k - 1 === 0 ? 1 : 0) : C[(s - 1) * W + (k - 1)];
      }
      C[i * W + k] = v >= cap ? cap : v;
    }
  }
  return C[n * W + m] >= cap ? cap : C[n * W + m];
}

// Enumerate all placements of a line consistent with vals, up to limit.
// Each placement is an Int8Array of 0/1 of length n.
function enumPlacements(vals: Int8Array, blocks: number[], limit: number): Int8Array[] | null {
  const n = vals.length;
  const m = blocks.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const rec = (pos: number, k: number): boolean => {
    if (out.length >= limit) return false;
    if (k === m) {
      for (let i = pos; i < n; i++) {
        if (vals[i] === 1) return true;
        cur[i] = 0;
      }
      out.push(Int8Array.from(cur));
      return true;
    }
    const L = blocks[k]!;
    // Try block k starting at every feasible s >= pos.
    for (let s = pos; s + L <= n; s++) {
      // cells [pos, s) must be empty-able (no known filled).
      let ok = true;
      for (let i = pos; i < s; i++) if (vals[i] === 1) { ok = false; break; }
      if (!ok) break; // a filled cell before s can never be skipped
      for (let i = s; i < s + L; i++) if (vals[i] === 0) { ok = false; break; }
      if (!ok) continue;
      if (s > 0 && vals[s - 1] === 1) continue;
      if (s + L < n && vals[s + L] === 1) continue;
      for (let i = pos; i < s; i++) cur[i] = 0;
      for (let i = s; i < s + L; i++) cur[i] = 1;
      if (s + L < n) cur[s + L] = 0;
      if (!rec(s + L + 1, k + 1)) return false;
    }
    return true;
  };
  rec(0, 0);
  if (out.length >= limit) return null;
  return out;
}

// ---- propagation ---------------------------------------------------------
// grid: Int8Array(w*h), row-major. Returns 'solved' | 'stalled' | 'bad'.
function propagate(p: Puzzle, grid: Int8Array): string {
  const { w, h } = p;
  const rowQ: number[] = [];
  const colQ: number[] = [];
  const rowIn = new Uint8Array(h);
  const colIn = new Uint8Array(w);
  for (let r = 0; r < h; r++) { rowQ.push(r); rowIn[r] = 1; }
  for (let c = 0; c < w; c++) { colQ.push(c); colIn[c] = 1; }
  const line = SCR.line;
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) unknown++;
  const setCell = (r: number, c: number, v: number): boolean => {
    const idx = r * w + c;
    if (grid[idx] === v) return true;
    if (grid[idx] !== -1) return false;
    grid[idx] = v;
    unknown--;
    if (!rowIn[r]) { rowQ.push(r); rowIn[r] = 1; }
    if (!colIn[c]) { colQ.push(c); colIn[c] = 1; }
    return true;
  };
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop()!;
      rowIn[r] = 0;
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
      const fixed = lineSolve(line.subarray(0, w), p.rows[r]!);
      if (fixed === null) return 'bad';
      for (let c = 0; c < w; c++) {
        if (fixed[c] !== -1 && !setCell(r, c, fixed[c])) return 'bad';
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop()!;
      colIn[c] = 0;
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
      const fixed = lineSolve(line.subarray(0, h), p.cols[c]!);
      if (fixed === null) return 'bad';
      for (let r = 0; r < h; r++) {
        if (fixed[r] !== -1 && !setCell(r, c, fixed[r])) return 'bad';
      }
    }
  }
  return unknown === 0 ? 'solved' : 'stalled';
}

function validate(p: Puzzle, grid: Int8Array): boolean {
  const { w, h } = p;
  const blocksOf = (vals: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const v of vals) {
      if (v === 1) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const eq = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < h; r++) {
    const vals: number[] = [];
    for (let c = 0; c < w; c++) vals.push(grid[r * w + c]!);
    if (!eq(blocksOf(vals), p.rows[r]!)) return false;
  }
  for (let c = 0; c < w; c++) {
    const vals: number[] = [];
    for (let r = 0; r < h; r++) vals.push(grid[r * w + c]!);
    if (!eq(blocksOf(vals), p.cols[c]!)) return false;
  }
  return true;
}

// ---- search --------------------------------------------------------------
// Iterative depth-first search on an explicit stack (recursion depth would
// overflow: fixing one block per level needs hundreds of levels).
let nodesUsed = 0;
let nodeLimit = 0;

type BranchSpec =
  | { kind: 'placements'; isRow: boolean; idx: number; items: Int8Array[] }
  | { kind: 'blocks'; isRow: boolean; idx: number; block: number; len: number; starts: number[] };

type Frame = { grid: Int8Array; spec: BranchSpec | null; next: number };

function chooseBranch(p: Puzzle, grid: Int8Array): BranchSpec | null {
  const { w, h } = p;
  let minUnk = Infinity;
  const rowUnk = new Int32Array(h);
  const colUnk = new Int32Array(w);
  for (let r = 0; r < h; r++) {
    let unk = 0;
    for (let c = 0; c < w; c++) if (grid[r * w + c] === -1) unk++;
    rowUnk[r] = unk;
    if (unk > 0 && unk < minUnk) minUnk = unk;
  }
  for (let c = 0; c < w; c++) {
    let unk = 0;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === -1) unk++;
    colUnk[c] = unk;
    if (unk > 0 && unk < minUnk) minUnk = unk;
  }
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestUnknown = Infinity;
  const line = SCR.line;
  for (let r = 0; r < h; r++) {
    const unk = rowUnk[r]!;
    if (unk === 0 || unk > minUnk + 3) continue;
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c]!;
    const cnt = countPlacements(line.subarray(0, w), p.rows[r]!, 512);
    if (cnt < bestCount || (cnt === bestCount && unk < bestUnknown)) {
      bestCount = cnt; bestIsRow = true; bestIdx = r; bestUnknown = unk;
    }
  }
  for (let c = 0; c < w; c++) {
    const unk = colUnk[c]!;
    if (unk === 0 || unk > minUnk + 3) continue;
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c]!;
    const cnt = countPlacements(line.subarray(0, h), p.cols[c]!, 512);
    if (cnt < bestCount || (cnt === bestCount && unk < bestUnknown)) {
      bestCount = cnt; bestIsRow = false; bestIdx = c; bestUnknown = unk;
    }
  }
  if (bestIdx < 0) return null;
  let vals: Int8Array;
  let blocks: number[];
  let n: number;
  if (bestIsRow) {
    vals = new Int8Array(w);
    for (let c = 0; c < w; c++) vals[c] = grid[bestIdx * w + c]!;
    blocks = p.rows[bestIdx]!;
    n = w;
  } else {
    vals = new Int8Array(h);
    for (let r = 0; r < h; r++) vals[r] = grid[r * w + bestIdx]!;
    blocks = p.cols[bestIdx]!;
    n = h;
  }
  if (bestCount <= 96) {
    const placements = enumPlacements(vals, blocks, 97);
    if (placements !== null && placements.length > 0) {
      return { kind: 'placements', isRow: bestIsRow, idx: bestIdx, items: placements };
    }
  }
  const starts = lineBlockStarts(vals, blocks);
  if (starts === null) return null;
  let bestBlock = -1;
  let bestStarts: number[] = [];
  for (let k = 0; k < starts.length; k++) {
    const list = starts[k]!;
    if (list.length > 1 && (bestBlock < 0 || list.length < bestStarts.length)) {
      bestBlock = k;
      bestStarts = list;
    }
  }
  if (bestBlock < 0) return null;
  return {
    kind: 'blocks', isRow: bestIsRow, idx: bestIdx,
    block: bestBlock, len: blocks[bestBlock]!, starts: bestStarts,
  };
}

function makeChild(p: Puzzle, frame: Frame): Int8Array | null {
  const spec = frame.spec!;
  const { w, h } = p;
  const child = Int8Array.from(frame.grid);
  if (spec.kind === 'placements') {
    const pl = spec.items[frame.next++]!;
    if (spec.isRow) {
      for (let c = 0; c < w; c++) child[spec.idx * w + c] = pl[c]!;
    } else {
      for (let r = 0; r < h; r++) child[r * w + spec.idx] = pl[r]!;
    }
    return child;
  }
  const s = spec.starts[frame.next++]!;
  const L = spec.len;
  if (spec.isRow) {
    for (let i = s; i < s + L; i++) child[spec.idx * w + i] = 1;
    if (s > 0) child[spec.idx * w + (s - 1)] = 0;
    if (s + L < w) child[spec.idx * w + (s + L)] = 0;
  } else {
    for (let i = s; i < s + L; i++) child[i * w + spec.idx] = 1;
    if (s > 0) child[(s - 1) * w + spec.idx] = 0;
    if (s + L < h) child[(s + L) * w + spec.idx] = 0;
  }
  return child;
}

function childCount(spec: BranchSpec): number {
  return spec.kind === 'placements' ? spec.items.length : spec.starts.length;
}

function dfs(p: Puzzle, initial: Int8Array): Int8Array | null {
  const stack: Frame[] = [{ grid: initial, spec: null, next: -1 }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1]!;
    if (frame.next === -1) {
      // First visit: propagate this node.
      if (nodesUsed >= nodeLimit) return null;
      nodesUsed++;
      const st = propagate(p, frame.grid);
      if (st === 'bad') { stack.pop(); continue; }
      if (st === 'solved') {
        if (validate(p, frame.grid)) return frame.grid;
        stack.pop();
        continue;
      }
      const spec = chooseBranch(p, frame.grid);
      if (spec === null) { stack.pop(); continue; }
      frame.spec = spec;
      frame.next = 0;
    } else if (frame.next < childCount(frame.spec!)) {
      const child = makeChild(p, frame);
      stack.push({ grid: child!, spec: null, next: -1 });
    } else {
      stack.pop();
    }
  }
  return null;
}

function solvePuzzle(p: Puzzle, budget: number): Int8Array {
  nodeLimit = nodesUsed + budget;
  const grid = new Int8Array(p.w * p.h).fill(-1);
  const solved = dfs(p, grid);
  if (solved !== null) return solved;
  // Best effort: propagate the initial grid and fill unknowns empty.
  const g2 = new Int8Array(p.w * p.h).fill(-1);
  propagate(p, g2);
  for (let i = 0; i < g2.length; i++) if (g2[i] === -1) g2[i] = 0;
  return g2;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let s = '';
    for (let c = 0; c < p.w; c++) s += grid[r * p.w + c] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---- main ----------------------------------------------------------------
const ids = readdirSync(INPUT).sort();
const puzzles: { id: string; p: Puzzle }[] = ids.map((id) => ({
  id,
  p: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')),
}));
// Smallest first, so the easy puzzles bank their answers early.
puzzles.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
for (const { id, p } of puzzles) {
  const grid = solvePuzzle(p, nodeCap(p.w * p.h));
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(p, grid));
}
