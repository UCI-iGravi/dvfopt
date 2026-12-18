# FSP 3D under `conditions='all'`, faster with the same results: design

Status: APPROVED by the user on 2026-12-11. Asked "Should I build options A and B on the
local research branch, with a short design and plan first and the same review process as
the last build, and then time them on a later night against tonight's B0039 result?", they
answered "Yes do that". This document writes down what they approved (options A and B as
put to them); the plan is `docs/superpowers/plans/2026-12-11-fsp-all-speed.md`.

## 1. Intent

The option `conditions='all'` (the 35 conditions a cell, built 2026-12-11, code 89a178e)
took 2 h 55 min for raw B0039 with four workers, against 49 min under the six. The user
asked: "Can we improve the speed up for this so it doesn't take as long". Their standing
rule for speed work: general same-result engineering (vectorise, compile, threads); no
setting tuned on our brains becomes a default.

## 2. Where the time goes (survey of 2026-12-11, research ledger ruling R217)

- 68 % of the wall is levels 0.01 to 0.0004. Each of those levels lasts as long as the slab
  of the first 48 planes, solved one slab at a time at the limit of 60 Newton steps; that
  slab runs alone, its three fellow workers idle, for about 3,330 of its 7,080 s.
- One step of that slab (planes 0 to 23 of raw B0039 from the stored final field at
  mu=0.0004, one process; 27 s a step on a quieter machine): the assembly `_cassemble` 47 %,
  the linear solve 14 %, the refining trials 9 %, `_crefused` 5.5 %, `low_after` 5.5 %, the
  update of `settled` after a step 4.1 %, `regions` 3.2 %, the first trial pass 2.6 %, every
  other part below 1.2 %.
- 86 to 90 % of the assembly is the curvature term, computed per condition from its own
  corners. Two throwaway designs computed the assembly on 1, 2, 4 and 8 threads and gave the
  solver's matrix and gradient bit for bit, on a crop and on a real step of the band.
- Ruled out earlier and still out: single precision (breaks down on the first planes), half
  of the matrix stored, the graphics card, threads in the linear solve beside a full pool
  (memory-bound), the rewritten assembly kernel of Task 10 (not the same bits, R208).

## 3. Goals, non-goals, anti-goals

- Goal: under `'all'` and under `'six'`, every field, every record and every report equal,
  bit for bit, to those of the code before this build (89a178e), for every thread count.
- Goal: a step of the first planes, alone, in at most about 60 % of today's time; the whole
  brain measured on a timing night (projection 1.5 to 2 h, not a promise).
- Non-goals: no change of the method, its defaults, its schedule, the step limit, the
  precision or the linear solver; no graphics card; no new dependency; the six's own kernels
  are not threaded (the six gets option B only, with the same bits).
- Anti-goals: a faster run whose field differs from the code before the build in any bit; a
  thread count tuned on our brains.

## 4. Approaches

- A (chosen): the per-condition routines of the cell element run on threads (numba
  `prange`), arranged so that no floating-point sum depends on the thread count.
- B (chosen): the bookkeeping of the Newton loop that is plain NumPy over the ~18 M
  conditions of the cells a step touches is compiled, with the same order of summation.
- Not built (the user's dials, they change results): a lower step limit on the first planes;
  the memory kit's speed in the machine's set-up.

## 5. Design

### 5.1 A: threads

- A new argument `threads` on `fsp_local`, `fsp_slabs` and the command line (`threads=N`).
  Default in `fsp_local`: `os.cpu_count()`; in `fsp_slabs`: each slab solve gets
  `max(1, os.cpu_count() // workers)`, and the start, which runs alone in the caller before
  the pool exists, gets that count times `workers`. A count is capped at numba's maximum
  (`numba.config.NUMBA_NUM_THREADS`); a count below 1 is refused. `fsp_local` sets it with
  `numba.set_num_threads` on entry and restores the previous count on exit.
- `threads` never changes a result, so it is not an option of the record: a resumed run may
  use another count. It appears in the log only.
- Threaded kernels (cell element only; `Mesh3`'s kernels are not touched): `_cassemble`,
  `_cvals_rows`, `_cvals_ids`, `_cgrads`, `_crefused`, `_csimplices`, and the scan of the
  start `_cinflate_loop`.
  - `_cassemble`: two phases per chunk of conditions. On the threads, the curvature term of
    each condition of the chunk goes into its own buffer (the solver's `_kind_psd`, a pure
    function of its inputs); then, on one thread and in the solver's order, the solver's
    scatter adds the buffers and the outer products into the matrix and the gradient.
  - The others: the index range is split into one contiguous chunk per thread, each chunk
    runs the existing serial loop, chunks write disjoint outputs. Where a kernel treats a run
    of rows as a whole cell, a chunk boundary is placed where a cell starts (kind 0).
    `_crefused`: each chunk takes its own maximum per region, and one serial pass takes the
    maximum of those (an integer maximum: order-free). The start's scan marks the vertices of
    the objecting conditions; the set of marked vertices, not the order of discovery, decides
    the next round: on the threads each cell of a round gets the set of its corners to mark,
    then one thread marks them in the order of the cells.
- Rules for every threaded kernel: no floating-point sum or product across chunks; no
  array expression inside a parallel function (numba would parallelise it); the output must
  not depend on the thread count.
- numba's threading layer is its default (OpenMP on this machine). If the timing night shows
  that idle threads slow the other workers, the remedy is the workers' threading layer or
  wait policy, never a tuned count.

### 5.2 B: compiled bookkeeping (the compiled 3D path, both conditions)

- `low_after`: one compiled merge of the two sorted id sets (the same ids, the same dtype).
- The update `settled[tv_m[alpha[tlab] > 0]] = False`: a compiled loop over the conditions
  (no temporary of 8 ids a condition).
- The trial passes (the first pass, the later passes of the halving loop, the refining
  trials): one compiled kernel forms, over the selected vertices and conditions, the
  per-region data term and barrier sum in the summation order of the NumPy code
  (`np.bincount` adds in input order; the data term of a vertex is `0.5 * ((x0 + x1) + x2)`
  of the squared differences; the barrier term is `kap * (-((s - sh) ** 2) * log(s / sh))`
  for `0 < s < sh`, as `bar` and `barsum`) and the per-region objection flag
  (`not (s_new >= KEEP * s_old)`, so NaN objects). The refining trials evaluate into a
  buffer reused across trials instead of a copy of every value. What works on arrays of the
  number of regions stays NumPy. Checked before the build: numba's `np.log` and that barrier
  formula equal NumPy's bit for bit on this machine (serial and parallel loops; numba 0.67,
  NumPy 2.5.2, no SVML).
- The NumPy path (no numba), 2D, `inplane` and the wide form are not changed.

### 5.3 Verification

- Before any change, the untouched solver (89a178e) writes baselines: under `'all'` the
  small cases of `test_fsp_cells.py`, two slab runs (one and two workers) and the 14 crops;
  on planes 0 to 23 of raw B0039, under both conditions, three Newton steps from the identity
  start at mu=0.05 and three from the stored final field at mu=0.0004. Each baseline is the
  field and the statistics of every report. Every task compares them bit for bit at
  `threads=1` and `threads=4`; the existing baselines of the six and the 192 old tests still
  pass.
- Each threaded kernel is compared with its serial self at 1, 2 and 4 threads on real
  arrays; each compiled piece of B with the NumPy lines it replaces.
- The timing night (after the build, through the night queue): raw B0039 under `'all'` with
  four workers and the default threads, compared by bytes with the field of the acceptance
  night of 2026-12-11 and by level walls; raw B0039 under the six against the stored da7605c
  field by bytes.

### 5.4 Left to the builder

- The chunk size of the two-phase assembly (the bits do not depend on it).
- The placement of the new kernels inside `fsp_local.py`.
