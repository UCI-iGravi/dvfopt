# FSP 3D under `conditions='all'`, faster with the same results: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

Status: APPROVED by the user on 2026-12-11 ("Yes do that", see the spec's status line),
carried out task by task with subagents.

**Goal:** The solver under `conditions='all'` runs faster on threads and with compiled
bookkeeping, and every output stays bit for bit what the code before the build (89a178e)
gives, for every thread count.

**Architecture:** Everything stays in the one solver file. The cell element's per-condition
kernels get threaded twins (numba `prange`) arranged so that no floating-point sum depends on
the thread count; the serial originals stay unchanged as the tests' references. The NumPy
bookkeeping of the Newton loop over the ~18 M conditions of a step gets compiled twins that
sum in NumPy's order. Baselines written by the untouched solver gate every task.

**Tech Stack:** Python 3.12 (the `.venv` of the main checkout), NumPy 2.5.2, numba 0.67
(threading layer OpenMP), pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-11-fsp-all-speed-design.md` (the binding
authority).

## Global Constraints

Where things are:

- Worktree `C:/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d`, branch `research/fsp-2d`,
  local only. Never push. Never touch another branch. Commit after every task.
- `S` = `docs/superpowers/notes/feasible-side-scripts` in the worktree. A task edits only the
  files its **Files** block names.
- NOT edited: `test_fsp_cells.py`, `six_baselines.py`, `test_fsp_scripts.py`,
  `test_compare_garanzha_2d.py`, `test_garanzha2d.py`, `other_measures.py`, `whole_cell.py`,
  anything outside `S`. In `fsp_local.py`: `class Mesh3`, the six's kernels and the serial
  cell kernels (`_cassemble`, `_cvals_rows`, `_cvals_ids`, `_cgrads`, `_crefused`,
  `_csimplices`, `_cinflate_loop`, `_kind_psd`, `_kval`, `_cell_vals`) stay as they are; the
  serial cell kernels are the references of the new tests.
- The baselines live in `benchmarks/output/feasible_side_speed/` of the main checkout (not in
  git). Task 1 writes them once with the untouched solver; nothing ever replaces them.
- Python, pytest and ruff run from the ROOT OF THE MAIN CHECKOUT with its `.venv`:

```bash
cd /c/Users/Andy/Documents/GitHub/UCI-iGravi/deformation-field-processing
PY=.venv/Scripts/python.exe
S=C:/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d/docs/superpowers/notes/feasible-side-scripts
$PY -m pytest "$S/test_fsp_speed.py" -q -p no:cacheprovider                        # SPEED: small cases and unit tests
FSP_CROPS=1 $PY -m pytest "$S/test_fsp_speed.py" -q -k crops -p no:cacheprovider   # CROPS: the 14 crops
FSP_BAND=1 $PY -m pytest "$S/test_fsp_speed.py" -q -k band -p no:cacheprovider     # BAND: 4 band cases, about 6 GB
$PY -m pytest "$S/test_fsp_cells.py" -q -p no:cacheprovider                        # CELLS: 90 passed, 28 skipped
$PY -m pytest "$S/test_fsp_scripts.py" "$S/test_compare_garanzha_2d.py" "$S/test_garanzha2d.py" \
    -q -p no:cacheprovider                                                         # OLD: 192 passed, about 10 min
$PY -m ruff check FILES && $PY -m ruff format --check FILES                        # RUFF, on the task's files
LC_ALL=C grep -n '[^ -~]' FILES                                                    # ASCII: must print nothing
tr -cd '\r' < "$S/fsp_local.py" | wc -c; wc -l < "$S/fsp_local.py"               # CRLF: the two numbers equal
```

  Do not set any thread variable. Tasks 2 to 6 end with SPEED, CROPS, CELLS, OLD, RUFF,
  ASCII and CRLF, then the commit. BAND is run by the controller after each task's review
  (it needs about 6 GB; the user works on this machine in the day).
- The machine: between 21:45 and 07:00 the night queue owns it. Check `date` before a long
  command; if it would run past 21:45, stop and report what is left.

What must hold:

- Bit for bit (spec section 3): every baseline comes back with the same bytes and the same
  report statistics, at every thread count the tests use. If one does not: STOP and report
  BLOCKED with the case, the thread count and the largest difference. No baseline is
  replaced, no test is loosened, no tolerance is introduced.
- Threaded kernels: no floating-point sum or product across chunks; no arithmetic on whole
  arrays inside a `parallel=True` function (allocation and slicing are fine); chunks write
  disjoint outputs; the output does not depend on the thread count; an empty chunk is
  allowed.
- Compiled bookkeeping: sums in NumPy's order. `np.bincount(lab, weights=w)` adds in input
  order from 0.0; `((x - y) ** 2).sum(1)` over 3 columns is `(q0 + q1) + q2` with
  `qk = dk * dk` (checked on this machine: not `q0 + (q1 + q2)`); `bar(s, sh)` is
  `-((s - sh) ** 2) * np.log(s / sh)`, so the barrier term of a value is
  `kap * ((-(d * d)) * np.log(s / sh))` with `d = s - sh`, counted when `s < sh and s > 0`
  (numba's `np.log` equals NumPy's bit for bit on this machine); a comparison with NaN
  objects where the NumPy code's `~(a >= b)` does.
- The NumPy path (`FSP_COMPILED=0`), 2D, `inplane` and the wide form behave as before: the
  compiled bookkeeping is used only when `COMPILED and mesh.dim == 3 and not inplane and not
  wide` (both conditions).
- `threads` is not an option of the record (a resumed run may use another count).
- No new dependency. Code and comments in plain ASCII; `ruff check` and `ruff format --check`
  pass on every file a task adds or edits. `fsp_local.py` keeps CRLF on every line; the new
  files are LF.
- Wording: a 3D result is never called "fold-free" or "0 folds" without naming the tests.
- Edit with the editing tool; never rewrite a file from a shell command. Commit messages end
  with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. More threads than work (a one-layer field, fewer rows than threads, empty chunks): the
   same bits, no error. (Tasks 2 and 5)
2. `threads` of 0 or below: `ValueError('threads must be 1 or more')`; above numba's maximum:
   capped; on the NumPy path: accepted and ignored. (Task 2)
3. A slab run resumed with another `threads` than it was started with: it continues and ends
   bit for bit as the uninterrupted run. (Task 2)
4. A trial pass where every region is selected (one region, the first planes' case) and one
   where none is; a value that is NaN, 0, negative or exactly at `s_hat`: the compiled sums
   and flags are NumPy's. (Task 4)
5. `low_after` with an empty `low`, an empty `tid`, every id leaving, every id entering, a NaN
   value: the same ids and dtype as the NumPy lines. (Task 3)

## File structure

| File (in `S`) | Change | Responsibility |
|---|---|---|
| `speed_baselines.py` | new | the cases, and the baselines written by the untouched solver |
| `test_fsp_speed.py` | new | every new test |
| `fsp_local.py` | edit | `threads=`, threaded twins of the cell kernels, compiled bookkeeping |

New kernels go at the end of the existing `if njit:` block of `fsp_local.py`.

---

### Task 1: Baselines of the code before the build, and the bit-for-bit tests

**Files:**
- Create: `S/speed_baselines.py`
- Create: `S/test_fsp_speed.py`

**Interfaces:**
- Produces: `speed_baselines.OUT` (`Path('benchmarks/output/feasible_side_speed')`);
  `speed_baselines.CASES` (name -> function `(**extra) -> (field, reports)`, `extra` passed
  on to the solver call); the name lists `SMALL`, `CROPS`, `BAND`; in the test file
  `check(name, **extra)`.
- Consumes: `test_fsp_cells.ALL_CASES` (name -> (field maker, keyword arguments); import the
  test module, do not copy it), `six_baselines.noise`, `six_baselines.crop`,
  `six_baselines.CROP_FILES`.

- [ ] **Step 1: Write `speed_baselines.py`.** Every case passes `log=None` and
  `on_level=lambda m, _f, _w, s: reps.append([str(m), s])` and returns the field and `reps`.
  The 29 cases:
  - SMALL (11): `all_<name>` for each name of `ALL_CASES`: `fsp_local(make(),
    conditions='all', **kw, **extra)`; `all_slabs_w1`: `fsp_slabs(noise((3, 14, 9, 10), 7), 6,
    mus=(0.05, 0.01), conditions='all', **extra)` (the input and levels of
    `test_fsp_cells.run_main`); `all_slabs_w2`: the same with `workers=2`.
  - CROPS (14): `all_crop_<name>` for each name of `CROP_FILES`: `fsp_local(crop(name),
    conditions='all', **extra)`.
  - BAND (4), on `benchmarks/output/feasible_side_inputs/b0039_z0_24.npy` (planes 0 to 23 of
    raw B0039, float64, dz = 0): `all_band_start`: `mus=(0.05,), max_newton=3,
    conditions='all'`; `all_band_late`: `mus=(0.0004,), max_newton=3, conditions='all',
    init=` planes 0 to 23 of
    `benchmarks/output/feasible_side_tets_night/vol_b0039_ac35/vol_b0039_ac35.npy`;
    `six_band_start` and `six_band_late`: the same under the six, the late one from planes 0
    to 23 of
    `benchmarks/output/feasible_side_raw_full_b0039_da7605c/raw_full_b0039_da7605c.npy`
    (both read with `mmap_mode='r'`, then `np.ascontiguousarray(f[:, :24], dtype=np.float64)`).
  - `__main__`: `assert fl.CODE == '4a7c5938472d' and fl.COMPILED`; for every case whose
    `OUT/<name>.npy` and `OUT/<name>.json` do not both exist, write both (the JSON is the
    reports); print the name, the last report's Newton count and the seconds.
- [ ] **Step 2: Write `test_fsp_speed.py`** with the marks `compiled_only` (as in
  `test_fsp_cells.py`), `crops` (`FSP_CROPS=1`) and `band` (`FSP_BAND=1`), and

```python
def check(name, **extra):
    want = np.load(spb.OUT / f'{name}.npy')
    want_reps = json.loads((spb.OUT / f'{name}.json').read_text())
    got, reps = spb.CASES[name](**extra)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert got.tobytes() == want.tobytes(), f'{name}: largest difference {np.abs(got - want).max():.3e}'
    assert json.loads(json.dumps(reps)) == want_reps


@compiled_only
@pytest.mark.parametrize('name', spb.SMALL)
def test_the_small_cases_give_their_baselines(name):
    check(name)
```

  and the same for `spb.CROPS` (mark `crops`) and `spb.BAND` (mark `band`). A missing
  baseline fails; it is not skipped.
- [ ] **Step 3: Write the baselines** with the untouched solver: `$PY "$S/speed_baselines.py"`.
  Expected: 29 cases written in about 15 minutes, about 6 GB at the band cases.
- [ ] **Step 4: SPEED (11 passed), CROPS (14 passed), BAND (4 passed)**: the same code gives
  its own bytes again. RUFF and ASCII on the two new files.
- [ ] **Step 5: Commit** (`FSP all-speed: baselines of the code before the build, and the
  bit-for-bit tests`).

### Task 2: `threads=` and the assembly on threads

**Files:**
- Modify: `S/fsp_local.py` (`fsp_local`, `fsp_slabs`, `main`, `OPTIONS`, `assemble_slots`,
  one new kernel)
- Modify: `S/test_fsp_speed.py`

**Interfaces:**
- Produces: `fsp_local(..., threads=None)`; `fsp_slabs(..., threads=None, **kw)`; the
  command-line option `threads=N`; `_threads_of(threads) -> int`;
  `_cassemble_threads(U, tv, kind, lf, gr, d2, w1, slot8, Hd, cols, g, off, koff0, T)` (the
  arguments and outputs of `_cassemble`, bit for bit); `ASSEMBLY_CHUNK = 256`.
- Consumes: `check` (Task 1).

- [ ] **Step 1: Write the failing tests.**
  - Parametrize the three baseline tests of Task 1 over `threads` in `[1, 4]`:
    `check(name, threads=threads)`.
  - `test_the_threaded_assembly_is_the_serial_one` over case in `['cluster', 'border']`
    (`crop('cluster')`; `ALL_CASES['border']`) and threads in `[1, 2, 4]`: a wrapper around
    `fl.assemble_slots` (monkeypatched) records copies of the arguments of its first call
    during `fsp_local(phi, conditions='all', mus=(0.05,), max_newton=1, log=None)` (assert
    that it recorded one); the reference is `assemble_slots(*args)` with
    `fl._cassemble_threads` monkeypatched to `fl._cassemble`; under
    `numba.set_num_threads(threads)` the real `assemble_slots(*args)` gives `Hd`, `cols` and
    `g` with the same bytes.
  - `test_more_threads_than_work`: `check('all_one_layer', threads=8)`.
  - `test_threads_are_checked`: `threads=0` raises `ValueError` matching
    `threads must be 1 or more`; `threads=10**6` gives the bytes of `threads=1` on
    `noise((3, 4, 5, 6), 3)` under `'all'`; with `monkeypatch.setattr(fl, 'COMPILED', False)`
    `threads=4` is accepted and gives the bytes of `threads=1` on the same field.
  - `test_the_thread_count_is_restored`: after `numba.set_num_threads(3)`, a call with
    `threads=2` and a call that raises inside `fsp_local` (an `init=` of the wrong shape) both
    leave `numba.get_num_threads() == 3`.
  - `test_a_resumed_slab_run_with_other_threads_ends_bit_for_bit`: the case `all_slabs_w1`
    with `threads=1`, keeping the field and statistics of its report of 0.05; then
    `fsp_slabs(noise((3, 14, 9, 10), 7), 6, mus=(0.05, 0.01), conditions='all', log=None,
    threads=3, resume=(field, 1, stat, 0.0))` has the bytes of the baseline `all_slabs_w1`.
  - `test_the_command_line_takes_threads_and_does_not_record_it`: `run_main` of
    `test_fsp_cells.py` with `'conditions=all', 'threads=2'`: status 0, the saved
    `out/run.npy` has the bytes of the baseline `all_slabs_w1`, and `rec['opts']` and
    `rec['settings']` have no key `threads`.
  Run SPEED: the new tests fail (no argument `threads`, no `_cassemble_threads`).
- [ ] **Step 2: `threads=`.**
  - `_threads_of(threads)`: `None` -> `os.cpu_count() or 1`; below 1 ->
    `ValueError('threads must be 1 or more')`; on the compiled path capped at
    `numba.config.NUMBA_NUM_THREADS`.
  - `fsp_local`: checks `threads` before any work; on the compiled path sets it with
    `numba.set_num_threads` and restores the previous count on every exit (a thin wrapper
    around the present body, renamed, with `try`/`finally`, is the smallest diff). On the
    NumPy path numba is not touched.
  - `fsp_slabs`: `threads` (default `os.cpu_count()`) is the run's total; each slab solve
    gets `max(1, threads // workers)` (through the slab solve's keywords, so it reaches the
    workers) and the start, which runs alone before the pool exists, that count times
    `workers`. It logs the two counts once when `log` is set.
  - `main`: `threads` joins `OPTIONS` and is passed as `threads=int(...)` to `fsp_slabs` or
    `fsp_local`; it is not put in `kw`, `head['opts']` or `head['settings']`.
  - Docstrings name the argument and say that it changes no result.
- [ ] **Step 3: `_cassemble_threads`** (`@njit(parallel=True, cache=True)`): rounds of
  `ASSEMBLY_CHUNK * numba.get_num_threads()` conditions, one buffer of that many 24 x 24
  blocks allocated once. Inside a round, `prange` over the threads, each running
  `_kind_psd` for its `ASSEMBLY_CHUNK` conditions into each condition's own block of the
  buffer (each chunk allocates its own scratch arrays); then, on one thread, the scatter of
  `_cassemble` (its loop body after the `_kind_psd` call, unchanged, reading the condition's
  block) for the conditions of the round in ascending order. `assemble_slots` calls it for a
  `MeshCell`.
- [ ] **Step 4: SPEED, CROPS, CELLS, OLD, RUFF, ASCII, CRLF.** For the report only (no gate:
  the machine is shared in the day): the seconds of `assemble_slots` on the arguments of
  one recorded step of `crop('cluster')` at 1, 2 and 4 threads (best of 3), once in this
  process and once in a process started as the slab workers are (the four `THREAD_VARS` at
  `'1'`): threads must speed up both, or the report says that they do not.
- [ ] **Step 5: Commit** (`FSP all-speed: threads= and the assembly on threads (same bits)`).

### Task 3: `low_after` and the update of `settled`, compiled

**Files:**
- Modify: `S/fsp_local.py` (the `low_after` call and the line
  `settled[tv_m[alpha[tlab] > 0]] = (False)` of the Newton loop; two new kernels)
- Modify: `S/test_fsp_speed.py`

**Interfaces:**
- Produces: `_low_after_c(low, tid, v_new, tau, s_hat) -> ndarray` (the ids `low_after`
  returns, same values and dtype, for a non-empty `tid`); `_unsettle(settled, tv_m, tlab,
  alpha) -> None`.
- Consumes: `check` (Task 1), `threads=` (Task 2).

- [ ] **Step 1: Write the failing tests.**
  - `test_the_compiled_low_after_is_the_numpy_one`: on seeded random sorted unique int64
    arrays (`low` of 0, 1 and 1000 ids; `tid` of 1 and 1000 ids, inside `low`, disjoint from
    it, overlapping it) and values with NaN, inf, exactly `TAU + s_hat`, below and above:
    `_low_after_c(low, tid, v, fl.TAU, s_hat)` equals `fl.low_after(low, tid, v, s_hat)` in
    values and dtype (Review Focus 5).
  - `test_the_compiled_unsettle_is_the_numpy_line`: `tv_m` of 4 and of 8 columns (int32),
    `alpha` with zeros: `_unsettle` leaves the `settled` that
    `settled[tv_m[alpha[tlab] > 0]] = False` leaves.
  Run SPEED: they fail.
- [ ] **Step 2: Implement.** `_low_after_c`: one two-pointer merge (an id of `low` not in
  `tid` stays; an id of `tid` is in the result when `v_new - tau < s_hat`). In the Newton
  loop, with `fast = COMPILED and mesh.dim == 3 and not inplane and not wide` (computed
  once): `low = _low_after_c(low, tid, v_try, TAU, s_hat) if fast and tid.size else
  low_after(low, tid, v_try, s_hat)`, and `_unsettle(settled, tv_m, tlab, alpha)` in place
  of the NumPy line when `fast`. `low_after` itself is not changed.
- [ ] **Step 3: SPEED, CROPS, CELLS, OLD, RUFF, ASCII, CRLF.**
- [ ] **Step 4: Commit** (`FSP all-speed: low_after and the settled update compiled (same
  bits)`).

### Task 4: The trial passes, compiled

**Files:**
- Modify: `S/fsp_local.py` (the step-length loop and the refining trials of the Newton loop;
  one new kernel)
- Modify: `S/test_fsp_speed.py`

**Interfaces:**
- Produces: `_region_terms(sel, A, vlab, alpha, u, u_in, dA, uA, store, tlab, vals, s_old,
  tau, s_hat, kap, keep, data, barr, obj) -> None`: for every vertex `i` (ascending) whose
  region `vlab[i]` has `sel` set: `xk = u[A[i], k] + alpha[vlab[i]] * dA[i, k]` (k = 0, 1, 2),
  stored to `uA[i, k]` when `store`; `dk = xk - u_in[A[i], k]`; `data[vlab[i]] += 0.5 *
  ((d0 * d0 + d1 * d1) + d2 * d2)`. For every condition `j` (ascending) whose region
  `tlab[j]` has `sel` set: `s = vals[j] - tau`; when `s < s_hat and s > 0`, `d = s - s_hat`
  and `barr[tlab[j]] += kap * ((-(d * d)) * np.log(s / s_hat))`; when `not (s >= keep *
  s_old[j])`, `obj[tlab[j]] = True`. The caller passes `data`, `barr` zero and `obj` False.
- Consumes: `check` (Task 1), `threads=` and `fast` (Tasks 2 and 3).

On the `fast` path (the NumPy path keeps its lines):
- the first pass: `s_new`, `uA`, `f_new` and the `redo` flags -> `_region_terms` with `sel`
  all True, `store=True` into a new `uA` of the shape of `dA`, `vals=v_try`; `f_new = data
  + barr`; `redo = obj`;
- a later pass: `sel=check`, `store=True`, `vals=v_try`; `f_new[check] = (data +
  barr)[check]`; `redo = obj`;
- a refining trial: `alpha=a2`, `sel=cand`, `store=False`, `vals=v2`, where `v2` is one
  buffer per step into which the `tsel` rows are evaluated (`vols_into(..., v2,
  rows=np.flatnonzero(tsel))`, no copy of `v_try`); `f2 = np.where(cand, data + barr,
  f_new)`; `bad = obj`; then the NumPy lines from `bad |= ...` on, and `v_try[ok[tlab]] =
  v2[ok[tlab]]` (those rows are `tsel` rows).
- `s_new` is not read after these lines, so the `fast` path does not keep it. Everything
  over the number of regions stays NumPy.

- [ ] **Step 1: Write the failing test.** `test_the_region_terms_are_the_numpy_sums` on
  seeded random states (ncomp 1, 3 and 50; `sel` all True, a random part, all False; `vals`
  with NaN, 0, negative and exactly `TAU + s_hat`; `s_old` with zeros): `data + barr` and
  `obj` equal the NumPy lines they replace (`np.bincount` over the selected vertices plus
  `barsum` over the selected conditions; the objection flags) bit for bit, and `uA` too when
  `store` (Review Focus 4). Run SPEED: it fails. (BAND is the end-to-end check: the band's
  first planes are one region with refining trials.)
- [ ] **Step 2: Implement** `_region_terms` and the three call sites.
- [ ] **Step 3: SPEED, CROPS, CELLS, OLD, RUFF, ASCII, CRLF.**
- [ ] **Step 4: Commit** (`FSP all-speed: the trial passes compiled (same bits)`).

### Task 5: Values, gradients, refused lengths and simplices of the cell element on threads

**Files:**
- Modify: `S/fsp_local.py` (the `MeshCell` branches of `vols_into` and `vols_ids_into`,
  `MeshCell.vols_grads`, `MeshCell.simplices`, the `_crefused` call of the Newton loop; new
  kernels)
- Modify: `S/test_fsp_speed.py`

**Interfaces:**
- Produces: `_cvals_rows_threads`, `_cvals_ids_threads`, `_cgrads_threads`,
  `_csimplices_threads`, `_crefused_threads`: the arguments and outputs of the serial kernel
  without `_threads`, bit for bit; `_chunk_bounds(n, k) -> int64 array` (`k + 1` ascending
  bounds from 0 to n, `(i * n) // k`; empty chunks allowed).
- Consumes: `check` (Task 1), `threads=` (Task 2).

- [ ] **Step 1: Write the failing test.** `test_the_threaded_cell_kernels_are_the_serial_ones`
  over kernel and threads in `[1, 2, 4]`, on arrays recorded (as copies) from the first
  Newton step of `crop('cluster')` under `'all'` (wrappers around `vols_into`,
  `MeshCell.vols_grads`, `MeshCell.simplices` and `_crefused`, monkeypatched), and on cut
  cases: rows that start or end inside a cell, fewer rows than threads, no rows. Outputs
  compared by bytes; `_crefused_threads` also from an `out` that is not zero. Run SPEED: it
  fails.
- [ ] **Step 2: Implement.** Each twin is `@njit(parallel=True, cache=True)`: `prange` over
  the chunks of `_chunk_bounds(n, numba.get_num_threads())`, each chunk calling the serial
  kernel on its slices (so its scratch arrays are its own). `_cvals_rows_threads` and
  `_cvals_ids_threads` first move each inner bound forward to the next row of kind 0
  (`kind[rows[b]] == 0`; `ids[b] % nq == 0`), so whole cells stay whole (the bits do not
  depend on it: `_cell_vals` equals `_kval` bit for bit). `_crefused_threads`: each chunk
  takes its maximum per region into its own row of a `(chunks, ncomp)` int8 array of zeros
  (a count is at most `SKIP_MAX` = 30); then one serial pass `out[r] = max(out[r], rows[c,
  r])`. The call sites above take the twins on the compiled path for a `MeshCell`.
- [ ] **Step 3: SPEED, CROPS, CELLS, OLD, RUFF, ASCII, CRLF.**
- [ ] **Step 4: Commit** (`FSP all-speed: values, gradients, refused lengths and simplices of
  the cell element on threads (same bits)`).

### Task 6: The start of the cell element on threads

**Files:**
- Modify: `S/fsp_local.py` (the `MeshCell` call in `inflate`; one new kernel)
- Modify: `S/test_fsp_speed.py`

**Interfaces:**
- Produces: `_cinflate_loop_threads(u, d, alpha, ut, ch, s_lim, tau, D, H, W, off, T)`: the
  arguments and the final `alpha` and `ut` of `_cinflate_loop`, bit for bit.
- Consumes: `check` (Task 1), `threads=` (Task 2).

Why it keeps the bits: inside a round, `u`, `ut` and `alpha` are only read, and a vertex is
marked when a condition of a cell around it objects and its `alpha` is above 0; the set of
marked vertices, not their order, decides the halvings and the next round's cells. A round
of the twin: the list of its cells is built as in the serial kernel (one thread); on the
threads, every cell of the round gets its 8-bit mask of corners to mark (an array with one
entry per cell of the round; each chunk with its own scratch arrays); then one thread walks
the cells in order and marks each corner of a mask that is not yet marked, as the serial
kernel does; the halving loop is the serial one.

- [ ] **Step 1: Write the failing test.** `test_the_threaded_start_is_the_serial_one` over
  threads in `[1, 2, 4]`: `fsp_local(f, conditions='all', mus=(), log=None, threads=t)` has
  the bytes of the same call with `fl._cinflate_loop_threads` monkeypatched to
  `fl._cinflate_loop`, for `f` in `noise((3, 10, 12, 11), 1)`, `noise((3, 9, 10, 11), 5,
  2.5)`, `crop('cluster')` and `crop('sliver')`. Run SPEED: it fails. (BAND's
  `all_band_start` is the end-to-end check.)
- [ ] **Step 2: Implement** `_cinflate_loop_threads` and its use in `inflate` for a
  `MeshCell` on the compiled path.
- [ ] **Step 3: SPEED, CROPS, CELLS, OLD, RUFF, ASCII, CRLF.**
- [ ] **Step 4: Commit** (`FSP all-speed: the start of the cell element on threads (same
  bits)`).

## After the tasks

- The whole-branch review (one reviewer, the most capable model) and at most one fix wave,
  then BAND once more.
- The timing night, through the night queue, written by the controller (not a task): raw
  B0039 under `'all'` with four workers and the default threads, the field compared by bytes
  with the field of the acceptance night of 2026-12-11 and the level walls with that night's;
  raw B0039 under the six against the stored da7605c field by bytes. The note's section 0 and
  the ledgers get the result.
