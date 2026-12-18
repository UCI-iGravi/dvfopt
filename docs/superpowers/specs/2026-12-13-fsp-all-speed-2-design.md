# FSP 3D under `conditions='all'`: a second same-result speed build (design)

Status: APPROVED by the user on 2026-12-13. The question put to them: "Do you want me to
build the first two speed changes (the new matrix build and the per-cell bookkeeping) into
the FSP solver script on the research branch, as local commits with nothing pushed, and then
run one acceptance night on raw B0039?" Their answer, word for word: "Yes investigate". It is
read as a yes to exactly that (ruling R251 in the ledger of the first speed build). Not
covered: pushing, merging pull request 134, changes 3 and 4 of the survey, other brains.

## 1. Intent

A brain under `conditions='all'` takes 1 h 55 min (raw B0039, four workers, code 1e01c2c).
The survey of 2026-12-13 (the note, section 0, bullet "NEWEST (2026-12-13 12:55)") found
that only a cheaper Newton step shortens it, and measured two changes that keep every bit.
This build makes them. It is general engineering: no setting, no tolerance, no default
changes, and nothing is tuned on a data set.

## 2. Where the time of a hard step goes (measured, 6 threads, a quiet machine)

One Newton step of the first planes at the last level: 8.75 to 9.06 s. The matrix build
3.4 to 3.6 s, the linear solve 2.4 s, the bookkeeping of the step length 2.2 s (of it the
regions 0.51 s, the refining trials 0.61 s, the cells around the moving vertices 0.14 s,
the merit before the step 0.14 s).

## 3. Goals, non-goals, anti-goals

Goals:

- Every output and every report statistic stays bit for bit what 1e01c2c gives (which gives
  what 89a178e gave), under `'all'` and under the six, at every thread count. The gate is
  the 30 stored baselines of the first speed build
  (`benchmarks/output/feasible_side_speed/`), compared by bytes at 1 and 4 threads. Nothing
  replaces a baseline.
- The matrix build of the cell element scales with the threads.
- The step-length bookkeeping stops paying per condition where a cell says the same.

Non-goals: the threaded matrix product and the compiled packing (change 3 of the survey),
the two small NumPy passes of change 4, a process affinity, an OpenMP wait policy, twins of
the value, refused-length and unsettle kernels that read cells in place of the per-condition
vertex table (about 0.3 s a step more for about 150 lines of kernels: left out).

Anti-goals: any change of a result, however small; a baseline replaced or a test loosened;
a new dependency; a new option of the record.

## 4. Approaches

For the matrix build: (a) today's two phases, the curvature blocks on the threads and one
thread scattering them (it gains nothing past 6 threads: the scatter is serial and reads
every block out of another core's cache); (b) a scatter on the threads by row ownership
(measured: 2.65 s against 2.88 s, not worth it); (c) each thread owns a band of the grid
and does both phases for its own rows (measured with a throwaway prototype, the same bits
at 6, 8, 12, 16 and 24 threads: 2.04 to 2.27 s against 2.88 to 3.42 s at 6 threads at the
last level, 1.02 s against 2.06 s at the first). Picked: (c).

For the regions: (a) today's union-find over the 16 M conditions of a step; (b) the same
union-find over the 459 thousand cells, with the 8 corners of a cell read once (prototype:
0.474 s to 0.060 s, the same labels). Picked: (b), where it is valid (section 5.2).

## 5. Design

Everything stays in `fsp_local.py`. Three changes, each its own commit.

### 5.1 The band assembly

`_cassemble_bands` replaces `_cassemble_threads`, and `ASSEMBLY_CHUNK` goes. The vertex
layers along y are cut into as many bands as there are numba threads (`_band_bounds`: bands
with about the same number of active conditions, counted by the layer of their cell). Each
band is one iteration of a `prange`: it walks the active conditions in ascending order,
computes the curvature block (`_kind_psd`) of every condition whose cell touches the band,
and adds the block, the `d2 g g^T` term and the gradient into the rows of its own vertices
only.

Why the bits hold: a row belongs to one band, so one thread makes all of its sums, in
ascending order of the conditions, exactly as the serial scatter does (a condition adds at
most one term to an entry). `_kind_psd` is a pure function of its inputs, so a condition
whose cell straddles two bands gives both the same block. The bounds only shape the load:
any ascending bounds from 0 to H give the same bits, including empty bands.

The bands run along y because that is what was measured. A field with fewer y layers than
threads gets the same bits and less speed-up (a `ponytail:` comment names the longest axis
as the upgrade).

### 5.2 The regions from the cells

`MeshCell` keeps the corner held in each slot of a kind (`kind_corner`) and whether some
kind uses all 8 corners (`full`: true for the 35 conditions, whose centre coefficient does;
false for a table of the six alone). `regions` takes an optional `whole=(mesh, tid)`: when
the simplices are every condition of whole cells (what `mesh.touching` returns) and the mesh
is `full`, `_uf_cells` does the union-find over the cells.

Why the labels are the same: the union attaches the larger root to the smaller, so the root
of a component is its lowest vertex and the labels depend on the partition alone; a kind that
uses all 8 corners joins all moving corners of its cell, which is what the per-cell union
does, and no other kind joins more; the label of a condition is that of the largest moving
vertex among its slots in both (the last moving vertex's when none moves).

A call without `whole` (the tests call `regions` on part of a cell's conditions) and a mesh
that is not `full` keep `_uf_tv`.

### 5.3 Four small passes of the step length

- `MeshCell.touching` marks the cells around the vertices in compiled code (`_ctouch`); the
  same sorted ids.
- The merit before the step (`f_old`) comes from `_region_terms` at length 0 on the compiled
  3D path: the same two sums in the same order (`u + 0 * d` is `u`; the sign of a zero is
  lost only before a square).
- The rows of the cut regions are found once a step, not once a refining trial.
- An accepted refining trial is copied by a compiled loop (`_take_sel`) in place of two
  masked NumPy passes.

The last three also run under the six (the compiled 3D path), so its tests and its band
baselines gate them too.

## 6. Verification

- Each task: the small cases and the unit tests, the 14 crops (both at 1 and 4 threads),
  the cell tests; the tests of the six for 5.3. New unit tests compare each new kernel with
  the form it replaces, by bytes.
- The night (the queue): the four band baselines (6 GB) first; then raw B0039 under `'all'`
  with four workers, its field compared by bytes with the field of the acceptance night of
  2026-12-11; raw B0039 under the six against the stored da7605c field by bytes; and 1e01c2c
  again under `'all'` with the same workers, for a wall of the same night. A wall is reported
  with the load of the machine beside it, never as a clean ratio if the night was disturbed.

## 7. Left to the builder

The exact loop shapes of the kernels, the names of local variables, and the layout of the
new tests, inside the plan's constraints.
