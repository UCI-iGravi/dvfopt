# FSP 3D under `conditions='all'`, a second same-result speed build: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

Status: APPROVED by the user on 2026-12-13 ("Yes investigate", see the spec's status line),
carried out task by task with subagents.

**Goal:** A Newton step under `conditions='all'` gets cheaper (the matrix build by bands of
the grid, the step-length bookkeeping by cell), and every output stays bit for bit what the
code before the build (1e01c2c) gives, at every thread count.

**Architecture:** Everything stays in the one solver file. The assembly kernel of the cell
element is replaced by one in which each thread owns a band of y layers and makes every sum
of its own rows; the regions come from the cells where the mesh allows it; four small passes
of the step length lose their per-condition NumPy temporaries. The stored baselines of the
first speed build gate every task.

**Tech Stack:** Python 3.12 (the `.venv` of the main checkout), NumPy 2.5.2, numba 0.67
(threading layer OpenMP), pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-13-fsp-all-speed-2-design.md` (the binding
authority).

## Global Constraints

Where things are:

- Worktree `C:/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d`, branch
  `research/feasible-side-projection`, local commits only. Never push. Never touch another
  branch. Commit after every task.
- `S` = `docs/superpowers/notes/feasible-side-scripts` in the worktree. A task edits only the
  files its **Files** block names: `fsp_local.py` and `test_fsp_speed.py`. Nothing else in
  `S` or outside it is edited (`speed_baselines.py`, `test_fsp_cells.py`,
  `test_fsp_scripts.py` and the rest stay as they are).
- In `fsp_local.py` these stay as they are: `class Mesh3`, `class Mesh2`, the six's kernels,
  and the cell kernels `_kind_psd`, `_kval`, `_cell_vals`, `_cvals_rows`, `_cvals_ids`,
  `_cgrads`, `_crefused`, `_csimplices`, `_region_terms`, and their threaded twins (`_uf_tv`
  changes only as Task 2 says).
- The baselines live in `benchmarks/output/feasible_side_speed/` of the main checkout (not in
  git; written by the solver before the first speed build). Nothing ever replaces them.
- Python, pytest and ruff run from the ROOT OF THE MAIN CHECKOUT with its `.venv`:

```bash
cd /c/Users/Andy/Documents/GitHub/UCI-iGravi/deformation-field-processing
PY=.venv/Scripts/python.exe
S=C:/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d/docs/superpowers/notes/feasible-side-scripts
$PY -m pytest "$S/test_fsp_speed.py" -q -p no:cacheprovider                        # SPEED: small cases and unit tests, about 1 min
FSP_CROPS=1 $PY -m pytest "$S/test_fsp_speed.py" -q -k crops -p no:cacheprovider   # CROPS: the crops at 1 and 4 threads, about 4 min
$PY -m pytest "$S/test_fsp_cells.py" -q -p no:cacheprovider                        # CELLS: 90 passed, 28 skipped, about 1 min
$PY -m pytest "$S/test_fsp_scripts.py" "$S/test_compare_garanzha_2d.py" "$S/test_garanzha2d.py" \
    -q -p no:cacheprovider -k "not published_listing and not non_square_grid"      # OLD: the six, about 2 min
$PY -m ruff check FILES && $PY -m ruff format --check FILES                        # RUFF, on the task's files
LC_ALL=C grep -n '[^ -~]' FILES                                                    # ASCII: must print nothing
tr -cd '\r' < "$S/fsp_local.py" | wc -c; wc -l < "$S/fsp_local.py"               # CRLF: the two numbers equal
```

  Do not set any thread variable (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`): the baselines were written without them. Do NOT
  run the band cases (`FSP_BAND=1`, about 6 GB): the night queue runs them. The `-k` of OLD
  deselects two tests that execute a downloaded script; never run OLD without it. A command
  that would run longer than the tool allows is split with `-k` (for example `-k "crops and
  B0"` and `-k "crops and not B0"`); every test still runs once.
- The machine is shared: the user works on it. One pytest process at a time. Between 21:45
  and 07:00 the night queue owns it: check `date` before a long command; if it would run past
  21:45, stop and report what is left.

What must hold:

- Bit for bit (spec section 3): every baseline comes back with the same bytes and the same
  report statistics, at 1 and 4 threads. If one does not: STOP and report BLOCKED with the
  case, the thread count and the largest difference. No baseline is replaced, no test is
  loosened, no tolerance is introduced.
- A kernel with `parallel=True`: no floating-point sum or product across iterations of the
  `prange`; no arithmetic on whole arrays inside it (allocation is fine); iterations write
  disjoint outputs; the output does not depend on the thread count or on how the work is
  cut; an iteration without work is allowed. The thread count is read in Python
  (`numba.get_num_threads()`) and passed in: numba caches no kernel that reads it.
- Compiled bookkeeping sums in NumPy's order (the facts are in the docstring of
  `_region_terms`).
- The NumPy path (`FSP_COMPILED=0`), 2D, `inplane` and the wide form behave as before. A
  compiled form of the step-length bookkeeping is used only under `fast` (the flag
  `_fsp_local` already computes: `COMPILED and mesh.dim == 3 and not inplane and not wide`).
- No new dependency, no new option, nothing new in a record. Code and comments in plain
  ASCII; `ruff check` and `ruff format --check` pass on every file a task edits.
  `fsp_local.py` keeps CRLF on every line; `test_fsp_speed.py` is LF.
- Wording: a 3D result is never called "fold-free" or "0 folds" without naming the tests.
- Edit with the editing tool; never rewrite a file from a shell command. Commit messages are
  passed with `git commit -F FILE` and end with the `Co-Authored-By` line the dispatch names.

## Review Focus

1. More bands than y layers, a band without a layer, an assembly with no condition: the
   same bits as one band, no error. (Task 1)
2. A field with the fewest y layers the cell element takes (H = 3) solved on 4 threads: the
   bits of 1 thread. (Task 1)
3. `regions` called without `whole` on part of a cell's conditions, and with `whole` on a
   table without a kind that uses all 8 corners: the union-find over the conditions, as
   before. (Task 2)
4. A refining trial in which every region is accepted, some are, none is: the compiled copy
   is the masked NumPy assignment. (Task 3)
5. The merit before the step where a displacement component is -0.0 or the input is 0: the
   compiled form has the bits of the NumPy sums. (Task 3)

## File structure

| File (in `S`) | Change | Responsibility |
|---|---|---|
| `fsp_local.py` | edit | the band assembly, the regions from the cells, four small passes |
| `test_fsp_speed.py` | edit | every new test; the assembly test rewritten for bands |

A new kernel goes beside the kernel it replaces or belongs with, inside the existing
`if njit:` block (each task says where).

---

### Task 1: The band assembly

**Files:**
- Modify: `S/fsp_local.py` (`_cassemble_threads` and `ASSEMBLY_CHUNK` removed; two new
  kernels in the place of `_cassemble_threads`; `assemble_slots`; the docstring of
  `assemble_slots`)
- Modify: `S/test_fsp_speed.py` (`test_the_assembly_gives_the_bits_of_one_chunk` replaced)

**Interfaces:**
- Produces: `_band_bounds(tv, kind, koff0, H, W, nth) -> int64 array of nth + 1 bounds`;
  `_cassemble_bands(U, tv, kind, lf, gr, d2, w1, slot8, Hd, cols, g, off, koff0, T, lo, H,
  W) -> None` (the first 14 arguments are those of `_cassemble_threads`). `assemble_slots`
  keeps its signature and its outputs, bit for bit.
- Consumes: `check`, `same_bits`, `compiled_only` of the test file.

- [ ] **Step 1: Write the failing tests** in `test_fsp_speed.py`, replacing
  `test_the_assembly_gives_the_bits_of_one_chunk`. Keep its recording of the first
  `assemble_slots` call of `fsp_local(phi, conditions='all', mus=(0.05,), max_newton=1,
  log=None)` (factor it into a helper both tests use) and its `cut(n)`.
  - `test_the_band_assembly_gives_the_bits_of_one_band` over case in `['cluster',
    'border']`. `H = mesh.shape[1]`. `run(part, lo, threads)`: under
    `numba.set_num_threads(threads)`, `fl.assemble_slots(*part)`, with `fl._band_bounds`
    monkeypatched to return `np.array(lo, dtype=np.int64)` when `lo` is given. For part in
    (the step, `cut(3)`, `cut(0)`): the reference is `run(part, [0, H], 1)` (one band on one
    thread: the serial order); `Hd`, `cols` and `g` have the same bytes for the solver's own
    bounds at 1, 2 and 4 threads, and at 4 threads for `lo` in `list(range(H + 1))` (every
    layer its own band: more bands than threads), `[0, 0, 3, 3, H, H]` (bands without a
    layer), `[0, H // 2, H]` and `[0, 1, H]`. The thread count is restored in a `finally`.
  - `test_the_band_bounds` on the recorded step of `'cluster'` (its `tv`, `kind`, and
    `mesh.koff0`, `H`, `W`): for nth in `(1, 2, 4, 7, 64)` the result is int64 of size
    `nth + 1`, starts at 0, ends at `H` and never decreases; for nth 1 it is `[0, H]`; for
    nth 4 no band holds more than half of the conditions (a condition counts in band c when
    `lo[c] <= cy < lo[c + 1]`, `cy = ((tv[:, 0] - koff0[kind]) % (H * W)) // W`); on no
    condition (`tv[:0]`, `kind[:0]`) the same shape rules hold.
  - `test_few_y_layers_on_four_threads`: `phi = sb.noise((3, 4, 3, 5), 21)`;
    `fl.fsp_local(phi, conditions='all', log=None, threads=4)` has the bytes of
    `threads=1`, and differs from `phi`.
  Run SPEED: the first two fail (`fsp_local` has no `_band_bounds`).
- [ ] **Step 2: Add the two kernels** where `_cassemble_threads` stands (leave it in place
  until Step 4):

```python
    @njit(cache=True)
    def _band_bounds(tv, kind, koff0, H, W, nth):
        """nth + 1 ascending bounds of vertex layers along y, from 0 to H: band c owns the
        vertices of the layers lo[c] .. lo[c + 1] - 1. The bands hold about the same number of
        the conditions, each counted in the layer of its cell. They shape the load only:
        _cassemble_bands gives the same bits for any ascending bounds from 0 to H."""
        hw = H * W
        m = tv.shape[0]
        cnt = np.zeros(H, dtype=np.int64)
        for t in range(m):
            cnt[((tv[t, 0] - koff0[kind[t]]) % hw) // W] += 1
        lo = np.empty(nth + 1, dtype=np.int64)
        lo[0] = 0
        c = 1
        run = 0
        for y in range(H):
            run += cnt[y]
            while c < nth and run * nth >= c * m:
                lo[c] = y + 1
                c += 1
        while c <= nth:
            lo[c] = H
            c += 1
        return lo

    @njit(parallel=True, cache=True)
    def _cassemble_bands(U, tv, kind, lf, gr, d2, w1, slot8, Hd, cols, g, off, koff0, T, lo, H, W):
        KU_PTR, KU_C = T[6], T[7]
        m = tv.shape[0]
        hw = H * W
        for c in prange(lo.size - 1):  # band c, its own scratch; it may hold no layer
            y0, y1 = lo[c], lo[c + 1]
            if y1 > y0:
                P = np.empty((24, 24))  # a block's entries outside its kind are not read
                Y = np.empty((3, 3))
                G = np.empty((3, 3))
                Vm = np.empty((3, 3))
                Um = np.empty((3, 3))
                A = np.empty((3, 3))
                Z = np.empty((3, 3))
                s = np.empty(3)
                dm = np.empty((3, 3))
                gv = np.empty(18)
                for t in range(m):  # every condition, in ascending order
                    q = kind[t]
                    v0 = tv[t, 0] - koff0[q]
                    cy = (v0 % hw) // W  # the y layer of the cell: its vertices are in cy, cy + 1
                    if cy + 1 < y0 or cy >= y1:
                        continue
                    _kind_psd(U, v0, q, w1[t], off, T, P, Y, G, Vm, Um, A, Z, s, dm, gv)
                    w = d2[t]
                    for ii in range(KU_PTR[q], KU_PTR[q + 1]):
                        ci = KU_C[ii]
                        vy = cy + ((ci >> 1) & 1)
                        if vy < y0 or vy >= y1:  # the row of another band
                            continue
                        r = lf[v0 + off[ci]]
                        if r < 0:
                            continue
                        for p in range(3):
                            g[3 * r + p] += w1[t] * gr[t, ci, p]
                        for jj in range(KU_PTR[q], KU_PTR[q + 1]):
                            cj = KU_C[jj]
                            qv = lf[v0 + off[cj]]
                            if qv < 0:
                                continue
                            sl = slot8[ci, cj]
                            cols[r, sl] = qv
                            for p in range(3):
                                gi = w * gr[t, ci, p]
                                for e in range(3):
                                    Hd[r, sl, p, e] += P[3 * ci + p, 3 * cj + e] + gi * gr[t, cj, e]
```

  The docstring of `_cassemble_bands` says what it computes (the first sentence of
  `_cassemble_threads`' docstring) and why its bits depend neither on the bounds nor on the
  thread count: a row belongs to one band, so one thread makes every sum into it, in
  ascending order of the conditions, as the serial scatter does (a condition adds at most
  one term to an entry); `_kind_psd` is a pure function of its inputs, so a condition whose
  cell lies across two bands gives both the same block.
- [ ] **Step 3: One comparison with the kernel being replaced**, not committed: on the
  recorded steps of `'cluster'` and `'border'`, `Hd`, `cols`, `g` of `_cassemble_bands` (the
  solver's bounds at 1, 2, 4 threads, and `list(range(H + 1))`) against `_cassemble_threads`
  (nth 1) on arrays set up as `assemble_slots` sets them up: the same bytes. Put its output
  in the report. If a byte differs: STOP, BLOCKED.
- [ ] **Step 4: Switch `assemble_slots`** to the new kernels for a `MeshCell`
  (`lo = _band_bounds(tv, kind, mesh.koff0, H, W, numba.get_num_threads())`, with the
  comment `# ponytail: bands along y only; the longest axis if fields with few y layers
  ever matter`), delete `_cassemble_threads` and `ASSEMBLY_CHUNK`, and bring the docstring
  of `assemble_slots` up to date (its last sentence names the kernel). Search the file for
  other mentions of the two removed names.
- [ ] **Step 5: SPEED, CROPS, CELLS, RUFF, ASCII, CRLF.** For the report only (no gate: the
  machine is shared): the seconds of `fl.assemble_slots` on the recorded step of
  `crop('cluster')` at 1, 2 and 4 threads, best of 5, before and after (the "before" from
  Step 3's process, where both kernels exist).
- [ ] **Step 6: Commit** (`FSP all-speed 2: the assembly by bands of y layers (same bits)`).

### Task 2: The regions from the cells

**Files:**
- Modify: `S/fsp_local.py` (`MeshCell.__init__`, a new kernel after `_uf_tv`, `regions`, the
  call of `regions` in the Newton loop of `_fsp_local`)
- Modify: `S/test_fsp_speed.py`

**Interfaces:**
- Produces: `MeshCell.kind_corner` ((nq, 8) int64, C-contiguous: the corner 0..7 held in
  slot j of kind q, so `mesh.off[mesh.kind_corner]` equals `mesh.kind_off`); `MeshCell.full`
  (bool: some kind uses all 8 corners); `_uf_cells(cells, H, W, off, kc, la, nA, vlab, tlab)
  -> int` (the outputs of `_uf_tv` on every condition of the cells `cells`, ascending);
  `_uf_number(parent, vlab, tlab) -> int` (the numbering of the components and the label of
  each simplex: the last two loops of `_uf_tv`, moved out of it unchanged and called by both
  kernels); `regions(n, A, tv_m, whole=None)` with `whole = (mesh, tid)`.
- Consumes: `same_bits`, `compiled_only`.

- [ ] **Step 1: Write the failing test**
  `test_the_regions_from_the_cells_are_those_from_the_conditions`:
  - `mesh = fl.MeshCell((6, 7, 8))`: `mesh.full`; `fl.MeshCell((6, 7, 8), fl.CELL_SIX).full`
    is False; `(mesh.off[mesh.kind_corner] == mesh.kind_off).all()`.
  - With a wrapper around `fl._uf_cells` that counts its calls: for the vertex sets `A`
    (sorted int64) a random fifth of the vertices, 12 random vertices, the one vertex
    `n // 2`, the two vertices `[0, n - 1]` and every vertex: `tid = mesh.touching(A)`,
    `tv_m, _ = mesh.simplices(tid)`; `want = fl.regions(n, A, tv_m)` does not call the
    wrapper; `got = fl.regions(n, A, tv_m, (mesh, tid))` calls it once; the counts are equal
    and `vlab`, `tlab` have the same bytes and dtype. The 12 vertices give more than one
    region, every vertex gives exactly one.
  - The six alone: `six = fl.MeshCell((6, 7, 8), fl.CELL_SIX)` and `A` = the two vertices
    `(z, y, x) = (2, 3, 4 + 1)` and `(2, 3 + 1, 4)` (corners 1 and 2 of the cell at
    (2, 3, 4); no tetrahedron of the six holds both): `fl.regions(n, A, tv_m)` gives 2
    regions, and `fl.regions(n, A, tv_m, (six, tid))` gives the same three outputs without
    calling the wrapper. The same `A` on `mesh` gives 1 region both ways.
  - In a solve: during `fl.fsp_local(sb.noise((3, 6, 7, 8), 3), conditions='all',
    mus=(0.05,), max_newton=2, log=None)` the wrapper is called at least once and a wrapper
    around `fl._uf_tv` is never called.
  Run SPEED: it fails (no attribute `full`).
- [ ] **Step 2: Implement.** In `MeshCell.__init__`: `self.kind_corner =
  np.ascontiguousarray(slotmap)` and `self.full = bool((slotmap ==
  np.arange(8)).all(1).any())`. The kernel, after `_uf_tv`:

```python
    @njit(cache=True)
    def _uf_cells(cells, H, W, off, kc, la, nA, vlab, tlab):
        """_uf_tv on every condition of the cells `cells` (ascending ids), read from the cells:
        tlab holds nq labels a cell, in the order of the kinds; kc[q, j] is the corner in slot
        j of kind q. For a table with a kind that uses all 8 corners (MeshCell.full) the
        labels are those of _uf_tv: the union attaches the larger root to the smaller, so a
        component's root is its lowest vertex and the labels depend on the partition alone;
        that kind joins all moving corners of its cell, which is the union made here, and no
        kind joins more."""
        nq = kc.shape[0]
        hw1, w1, hw = (H - 1) * (W - 1), W - 1, H * W
        parent = np.arange(nA)
        l8 = np.empty(8, dtype=np.int64)
        for ic in range(cells.size):
            cell = cells[ic]
            cz = cell // hw1
            rem = cell - cz * hw1
            cy = rem // w1
            v0 = cz * hw + cy * W + (rem - cy * w1)
            rc = -1
            for c in range(8):
                t = la[v0 + off[c]]
                l8[c] = t
                if t > rc:
                    rc = t
            base = ic * nq
            for q in range(nq):
                r = -1
                for j in range(8):
                    t = l8[kc[q, j]]
                    if t > r:
                        r = t
                tlab[base + q] = r
            if rc < 0:
                continue
            for c in range(8):
                t = l8[c]
                if t < 0 or t == rc:
                    continue
                a = t
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                b = rc
                while parent[b] != b:
                    parent[b] = parent[parent[b]]
                    b = parent[b]
                if a != b:
                    parent[max(a, b)] = min(a, b)
```

  and then `return _uf_number(parent, vlab, tlab)`. `_uf_number` (placed before `_uf_tv`)
  is the numbering loop and the last loop of `_uf_tv` (`num`, `count`, `vlab`, then
  `tlab[i] = vlab[r] if r >= 0 else vlab[nA - 1]` over `tlab.size`, with
  `nA = parent.size`), moved there without a change of an operation; `_uf_tv` ends with the
  same `return _uf_number(parent, vlab, tlab)`, so the block exists once. In `regions`, inside the branch `COMPILED and tv_m.shape[1] == 8`: when `whole`
  is given and `whole[0].full`, `cells = np.ascontiguousarray(tid[:: mesh.nq] // mesh.nq)`
  and `_uf_cells(cells, mesh.shape[1], mesh.shape[2], mesh.off, mesh.kind_corner, la,
  A.size, vlab, tlab)`; otherwise `_uf_tv` as now. The docstring of `regions` says what
  `whole` is and what the caller promises (every condition of whole cells, in the order of
  `mesh.touching`). The Newton loop passes `(mesh, tid) if cells else None` (there `cells`
  is the flag of `conditions='all'`).
- [ ] **Step 3: SPEED, CROPS, CELLS, RUFF, ASCII, CRLF.**
- [ ] **Step 4: Commit** (`FSP all-speed 2: the regions from the cells (same labels)`).

### Task 3: Four small passes of the step length

**Files:**
- Modify: `S/fsp_local.py` (`MeshCell.touching`; in the Newton loop of `_fsp_local` the lines
  of `s_old` and `f_old`, the refining trials; two new kernels after `_region_terms`)
- Modify: `S/test_fsp_speed.py`

**Interfaces:**
- Produces: `_ctouch(verts, D, H, W, flag) -> None` (`flag[c] = True` for every cell c with a
  corner in `verts`, int64 vertex ids); `_take_sel(dst, src, ok, tlab) -> None`
  (`dst[j] = src[j]` for every j with `ok[tlab[j]]`).
- Consumes: `_region_terms` (unchanged), `same_bits`, `compiled_only`.

- [ ] **Step 1: Write the failing tests.**
  - `test_the_compiled_touching_is_the_numpy_one`: for `fl.MeshCell` of shapes `(2, 3, 3)`
    and `(6, 7, 8)` and the vertex sets: each of the 8 corner vertices of the grid alone, one
    interior vertex, three seeded random sets (sorted, without repeats), every vertex, and
    `np.empty(0, dtype=np.int64)`: `mesh.touching(v)` equals, in values and dtype, the call
    under `monkeypatch.setattr(fl, 'COMPILED', False)`, and `mesh._cflag` holds no True
    after each call.
  - `test_the_compiled_copy_is_the_masked_assignment`: seeded, ncomp in `(1, 3, 50)`, `tlab`
    int32 of 400 labels, `ok` all True, a random part, all False: `_take_sel(dst, src, ok,
    tlab)` leaves the `dst` that `dst[ok[tlab]] = src[ok[tlab]]` leaves (bytes).
  - `test_the_merit_before_the_step_is_the_trial_sums_at_length_0`: seeded states built as in
    `test_the_region_terms_are_the_numpy_sums` (ncomp 1, 3, 50; values at the edges: NaN, 0,
    negative, exactly `tau + s_hat`; move that test's state builder into a helper both tests
    use, without changing what that test checks), with some entries of `u` set to -0.0, some of `u_in` to
    0.0 and to -0.0, and `dA` with entries of magnitude 1e6: with `rA = u[A] - u_in[A]`, `v_old` the values and
    `s_old = v_old - tau`, the NumPy lines `np.bincount(vlab, weights=0.5 * (rA**2).sum(1),
    minlength=ncomp) + fl.barsum(s_old, s_hat, kap, tlab, ncomp)` have the bytes of
    `data + barr` after `fl._region_terms(np.ones(ncomp, bool), A, vlab, np.zeros(ncomp), u,
    u_in, dA, dA, False, tlab, v_old, s_old, tau, s_hat, kap, keep, data, barr, obj)` from
    zeros, and `dA` is unchanged.
  Run SPEED: the first two fail (no `_ctouch`, no `_take_sel`); the third passes already (it
  pins the fact the solver edit of Step 2 rests on).
- [ ] **Step 2: Implement.**
  - `MeshCell.touching`: on the compiled path the cells are marked by `_ctouch(
    np.ascontiguousarray(verts, dtype=np.int64), D, H, W, flag)` (for each vertex its up to
    8 cells, the bounds tests of the NumPy lines); the NumPy lines stay for
    `not COMPILED`; the tail (`np.flatnonzero`, the reset of the flags, the ids) is shared.
  - `f_old` under `fast`: `v_old = vol[tid]`, `s_old = v_old - TAU`, then `_region_terms`
    as in the test (all regions selected, `alpha` of zeros, `store` False, `dA` in the place
    of `uA`, which is not written), `f_old = data + barr`; the other paths keep today's two
    lines. A comment says why the bits hold: `u + 0 * d` is `u` (the direction is finite
    here), and the sign of a zero is lost only before a square.
  - The refining trials: `np.flatnonzero(tsel)` is made once, in the first trial of a step
    (`if not j:`), and passed as `rows=` in every trial (all paths).
  - Under `fast`, `_take_sel(v_try, v2, ok, tlab)` in place of
    `v_try[ok[tlab]] = v2[ok[tlab]]`; the other paths keep that line.
- [ ] **Step 3: SPEED, CROPS, CELLS, OLD, RUFF, ASCII, CRLF.**
- [ ] **Step 4: Commit** (`FSP all-speed 2: four small passes of the step length (same
  bits)`).

## After the tasks

- The whole-branch review (one reviewer, the most capable model allowed) and at most one fix
  wave.
- The controller's clocks of one hard step, in the day on a quiet machine, single process.
- The night, through the night queue, written by the controller (not a task): the band
  baselines first; raw B0039 under `'all'` with four workers and the default threads, the
  field against the acceptance night's by bytes; raw B0039 under the six against the stored
  da7605c field by bytes; 1e01c2c under `'all'` again with the same workers for a wall of the
  same night. Then the note's section 0, the ledgers and the memory.
