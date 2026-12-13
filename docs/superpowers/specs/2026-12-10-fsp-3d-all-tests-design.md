# FSP in 3D that passes every fold test ("option A"): design

Status: APPROVED by the user on 2026-12-11 ("Sure will this give us full 0 folding cells").
Section 9 holds the full-size numbers of the night of 2026-12-10, made with throwaway code.
The build follows the plan `docs/superpowers/plans/2026-12-11-fsp-3d-all-tests.md`. One
wording fix after the approval: section 6, test 4 names the switches that force the multigrid
on a test-size field, as the plan does.

Background and every measurement quoted here: the note
`docs/superpowers/notes/2026-11-17-3d-review-feasible-side-projection.md`, section 0 (the first
three bullets of "WHERE THINGS STAND NOW"), section 5.11 and section 7b item 16.

## 1. What this is, and why

FSP (feasible-side projection, `docs/superpowers/notes/feasible-side-scripts/fsp_local.py`)
corrects a 3D displacement field so that no cell folds, staying as close to the input as it
can. Today "no cell folds" means one test: the 6 tetrahedra of every cell keep a positive
volume (the package's simplex-3D certificate). On 2026-12-10 the seven corrected cohort
volumes were counted under the checks other groups run, and every one still folds there:
18,603 to 26,413 voxels with a central-difference Jacobian <= 0, and 0.37 to 0.56 % of cells
with a folded corner. The cause is the test, not the method.

There are three tests, and each speaks about a different way of filling in between the voxels:

| Test | What it checks | Who uses it |
|---|---|---|
| the six | the 6 Kuhn tetrahedra of a cell | this package (simplex-3D) |
| the ten | 8 corner tetrahedra + 2 central ones | Liu et al., IJCV 2024 |
| the whole cell | the Jacobian of the trilinear map on the whole cell (27 Bernstein coefficients) | what a resampler applies; Zhao, Zhou, Liao 2026 |

None implies another. The usual voxel check (central-difference Jacobian) passes once the 8
corner tetrahedra do.

A trial in throwaway code (14 small 3D crops, 129,501 cells) measured what it costs to enforce
more. The user chose the arm on 2026-12-10 ("A"): **35 conditions a cell, so that an output
passes all three tests and the usual check by construction.** This document says how that is
built into the tracked solver.

## 2. Goals, non-goals, anti-goals

Goals:

1. On a 3D field the solver can enforce the 35 conditions (section 4.1). Every output then
   passes the six, the ten, the usual check and the whole-cell test, by construction, and each
   run proves it with counts made by code apart from the solver.
2. Today's behaviour (the six) does not change by one bit, and is still selectable.
3. A whole volume of the cohort's size (528 x 320 x 456) runs under the 35 conditions with the
   slab driver in the memory this machine has at night, in hours, not nights. The reference is
   this PC (i7-13700; 37 to 38 GB free in the night of 2026-12-10, less on a night when more
   programs are left open), four workers (the machine is memory-bound
   around four processes), slabs of 24 planes as today. Time and memory at full size are
   reported (section 9), not gates of the build: the gate is the counts of section 4.5. What
   is reasonable is the user's to say on those numbers. Measured with the throwaway code: a
   whole brain in 2 h 55 min (49 min today), with 30 GB held by the solver's processes.
4. The start of a run needs no memory per condition of the whole volume, under either test.

Non-goals (not built here): moving FSP into the `dvfopt` package (on hold, the user's
decision); any change to the 2D solver (2D has no such gap); the in-plane mode (`inplane=True`)
and the wide form (`wide > 0`) under the 35 conditions; the other arms of the trial (14, 16,
32, 34 tetrahedra; 27 or 33 conditions); a GPU path; changes to the barrier, the levels, the
wall or the default start.

Anti-goals (would make this a failure even if it runs): a setting tuned on our brains; two
code paths that can drift apart unnoticed; a 3D result called "fold-free" or "0 folds" without
the tests named; the pin chain offered as a method or a fallback (the user, 2026-12-10: "that
is only for comparison if at all and not for methods").

## 3. Constraints

- DVF only: nothing reads or edits the correspondences (diagnosis-only reads by the existing
  readers stay as they are).
- The code lives in `docs/superpowers/notes/feasible-side-scripts/` on the local branch
  `research/fsp-2d`. Nothing under `dvfopt/`, `benchmarks/` or `tests/` changes.
- No new dependency. numba stays optional: the NumPy path (`FSP_COMPILED=0`) is the reference
  and must run the 35 conditions on small fields.
- Code and comments in plain ASCII; `ruff check` and `ruff format --check` pass on the solver
  file, its test file and every file this build adds or edits (today they pass on the solver
  and its tests; the record scripts of the folder are not clean and are left as they are,
  but for the two counting scripts once section 4.5 edits them).
- The branch's test file passes unchanged (192 tests today) plus the new tests of section 6.
- Full volumes run at night only, through the queue; by day only light work.
- Speed work is general same-result engineering. No default is set from our brains.

## 4. The design

### 4.1 The 35 conditions of a cell

A cell has 8 corners; corner i sits at (z, y, x) = (i >> 2, (i >> 1) & 1, i & 1). With the
displaced corner positions, a cell has 4 edges along z, 4 along y, 4 along x. A *condition* is
a weighted sum of determinants det(e1, e2, e3) of three cell edges, divided by 6, so that
every condition equals 1/6 on an undeformed cell. The 35:

- **27 Bernstein coefficients** of the Jacobian of the trilinear cell map, index (lz, ly, lx)
  in {0,1,2}^3. Name the z-edge by the (y, x) of its foot (cy, cx), the y-edge by (cz, cx2),
  the x-edge by (cz2, cy2). The coefficient (lz, ly, lx) is the mean of det(z-edge, y-edge,
  x-edge) over the triples with cz + cz2 = lz, cy + cy2 = ly, cx + cx2 = lx (1, 2, 4 or 8
  determinants: 64 in all, each in exactly one coefficient). The 8 coefficients with every
  index in {0, 2} are the 8 corner tetrahedra.
- **the six** Kuhn tetrahedra (today's test; each is one of the 64 determinants).
- **the central pair**: the tetrahedra on corners (1, 2, 4, 7) and (0, 3, 5, 6), each divided
  by its rest determinant (+-2).

Every condition must stay above the same wall as today, TAU = 0.0101 on its value (0.0606 in
determinant units). What that gives, by construction:

- the six: enforced directly;
- the ten: the 8 corner coefficients and the central pair, enforced directly;
- the usual check: the central-difference Jacobian at a voxel is the mean of the 8 corner
  determinants around it, so it is at least 0.0606;
- the whole cell: the Jacobian of the trilinear map at any point of a cell is a weighted mean
  of the 27 coefficients with non-negative weights, so it is at least 0.0606 everywhere.

The identity satisfies all 35 with room, so the method does not change: the same start from
the identity, the same barrier and levels, the same Newton steps and step rule.

### 4.2 One option, and what it refuses

`conditions='six'` (the default: today's behaviour, bit for bit) or `conditions='all'` (the 35)
on `fsp_local`, on `fsp_slabs`, and on the command line (`conditions=all`).

Under `'all'` these are refused at entry with a `ValueError` that says why: a 2D field;
`inplane=True`; `wide > 0`; a grid with fewer than 3 voxels along y or x (the 27 matrix slots
of a vertex would coincide); a field of 2^31 voxels or more (the table of vertices holds
32-bit ids). Everything else works as under the six: `start='multiscale'`,
`init=` / `fixed=`, `budget`, `refine`, `hold`, `near`, the multigrid, the slab driver with its
workers, resume and saved runs. A saved run records its `conditions` (among the options of
the run, and only when it is `'all'`); resuming it under the other value is refused. A record
without the field is read as `'six'`; the record format does not change otherwise.

**The default stays `'six'` in this build.** Making `'all'` the 3D default is one line and a
separate decision for the user, to be taken on the full-size evidence of section 7.

### 4.3 Where it goes in the code

The tetrahedron kernels and `Mesh3` stay as they are and keep serving `'six'`: the class, its
attributes, methods and orderings are not edited (the existing tests build `Mesh3` directly).
Where "the existing tests pass unchanged" and convenience collide, the tests win. Beside them:

- a second 3D mesh class for cells, a sibling of `Mesh3` with the same attribute names and
  values (`wide` 0) and `kind` running over the 35 conditions (8 vertex slots a condition, 27
  matrix slots a vertex in place of 15), with the NumPy reference methods (values, gradients,
  Hessians) and the tables of the 35 conditions, generated at import from their definition
  and checked by asserts (rest value 1/6; 27 slots);
- compiled kernels for it: one condition's value; all conditions of a cell at once; values by
  rows and by ids; the start's loop; the smallest value without an array; value and gradient;
  the step-length filter (the cubic along a step is the weighted sum of the members' cubics);
  the curvature term; the assembly into matrix slots; the vertex table; the regions;
- the solver's module-level functions that today assume four vertices a simplex take the mesh
  and use its kernels (`complete_near_wall` is one of them). `fsp_local` picks the mesh from
  `conditions`.

The linear solver needs no change: `solve_slots`, the sparse path and the multigrid read the
matrix by slots and take any number of them (the diagonal block is the middle slot; the
coarse levels have their own 27 slots a box). They ran with 27 slots under the trial's tables
32 and 34, under the cell element with the multigrid forced on a crop (`mg_min=1`), and at
full size in the night of 2026-12-10 (section 9: a whole volume under the cell element, every
linear solve of its 2,302 Newton steps by the multigrid).

**The curvature term of a condition is the sum of its members' positive parts**, each in the
solver's existing closed form: for a member det(e1, e2, e3) with corner-to-edge incidence K
(8 x 3), M = K^T K, TQ = K M^(-1/2) and Y = M^(-1/2) [e1; e2; e3], det(E) = sqrt(det M) det(Y),
and the positive part of the member's Hessian is today's closed form at Y carried to the
corners by TQ. For a tetrahedron this is today's term exactly. The NumPy path uses the same
sum, so the two paths agree to rounding.

Source to port, all of it checked on 2026-12-10 and kept as a record in
`feasible-side-scripts/tets_trial/`: `cell_mesh.py` (the NumPy reference element),
`cell_kernels.py` (the compiled element, with its self-check), `make_tets_c.py` (the start of
4.4). They were written as a spike: the builder ports them with tests, and does not import
them.

### 4.4 A start that keeps nothing per condition (both tests)

Today the compiled start holds two 8-byte values per tetrahedron of the whole field (3.67 GB
each on a cohort volume; with 35 conditions it would be 21 GB each). The new start keeps
none: a condition's value at the start of a pass is computed again, and only when its trial
value is under the start's slack limit. Under the six this gives today's outputs bit for bit
(checked on the 14 crops) and lowers the start's peak on a cohort volume from 17.7 GB (today,
under the six) to 11 to 15 GB: in the night of 2026-12-10 the start of a whole volume peaked
at 12.2 GB under 16 tetrahedra, at 14.6 GB under 34 and at 11.1 GB under the 35 conditions
(the largest working set of the process that holds the volume, read once a minute). Under
the six the new start has not yet run at full size.

Why the six keep their bits: the start never lets a condition end below its slack limit, so
the value that is stored today never decides whether a condition objects; the two forms can
differ only where an accepted value lands within rounding of that limit. Four tables of
tetrahedra on the 14 crops gave no difference, and acceptance run 0 (section 7) checks a
whole brain. If a baseline of the six does not come back bit for bit, the build stops there
and the difference is explained first; no baseline is replaced.

The values are needed again when levels follow in the same call (a run without the slab
driver). There the six keep today's start, so that path does not change at all, and under
the 35 conditions the values are computed once after the start. The start alone, which is
what the slab driver runs on a whole volume, keeps none under either test.

### 4.5 What a run reports

Every level: as today (the 6-tet census), plus the smallest value over all enforced conditions
(a level whose smallest value is under the certificate's threshold, 0.01, fails as a level
with folds does today).
At the end of a run under `'all'` the command line also counts the output under every test
with the existing scripts, which share no code with the solver's kernels
(`other_measures.py`: the usual check, the corners, the central pair, the ten;
`whole_cell.py`: the whole-cell test), writes the counts into the run's record, and ends
with an error status if any count is not 0. The counts: voxels with a central-difference
Jacobian <= 0; cells failing the six; cells with a corner <= 0; cells failing the central
pair; cells failing the ten; whole cell: folded at a corner, folded only inside, undecided
(an undecided cell cannot occur when all 27 coefficients are positive, so one is an error
too). They run inside the command line at the end of the run, for a whole volume as well
(their cost there: section 9). The two scripts take a path and print today; they may be
given return values and an entry that takes an array, without a change to what they
compute, and they must not use the solver's kernels. Reports say "passes the six, the ten,
the usual check and the whole-cell test" with the counts, never a bare "0 folds".

### 4.6 Speed: the assembly kernel

As first built, the assembly is half of the time under the 35 conditions (2.4 times the
tetrahedra's a step); everything else costs what 34 tetrahedra cost. One piece of general
engineering is in scope: symmetric updates, and one accumulation and one write into the matrix
per cell in place of one per condition. Same mathematics, different rounding, so it is taken
only if the assembled matrix still equals dense algebra to 1e-13, the test fields keep their
Newton counts within 2 and their L2 within 1e-4 relative, and it is faster on the crops by at
least 5 % (the lower of two runs before against the lower of two after, on a quiet machine,
so that timing noise does not decide).

## 5. Approaches considered

**Which test** (measured on the 14 crops; the user picked the last row):

| Arm | Passes | L2 against today (median) | Time against today |
|---|---|---|---|
| leave the six, name the test in every report | the six only | 1 | 1 |
| six + ten (16 tetrahedra) | six, ten, usual check; the trilinear map still folds inside 0.63 % of cells | 1.13 | 1.6 x |
| 34 tetrahedra | all three on these crops, in fact; nothing guarantees it (on a whole brain one cell fails) | 1.165 | 2.7 x |
| **the 35 conditions ("A")** | **all three, by construction** | **1.14** | **3.2 to 3.5 x** |

On one whole brain (section 9) the same order holds. 16 tetrahedra take 1.8 times today's time
and leave 38,756 cells whose trilinear map folds inside. 34 tetrahedra take 3.2 times today's
time and still leave one such cell of 76 million. The 35 conditions take 3.6 times today's
time as measured (3.1 to 3.3 times on a quiet machine, an estimate: about what the 34
tetrahedra take), leave none, and end, on planes 24 to 503, 2 % farther from the input than
the 16 tetrahedra and 2 % nearer than the 34.

**How to build it** (my calls, for the user to correct):

- *One element for everything* (the six become 6 of the cell's conditions): one code path, but
  measured about 15 % slower than the tetrahedron kernels on the same conditions, and today's
  outputs would change at rounding level. Rejected.
- **The cell element beside the tetrahedron kernels, chosen by one option; a test holds the
  two together** (section 6, test 3: the six run through the cell element must give the
  tetrahedron path's numbers). Picked: today's results stay reproducible to the bit.
- *Keep the trial's patch-at-import module*: right for a spike, wrong for code that stays.
  Rejected.

**One wall for all 35 conditions.** A lower wall for the 29 added conditions (other groups'
checks only ask for > 0) was not tried: it would be a second knob for a gain I expect to be
small.

## 6. Tests ("done" by day)

1. The element against its reference: values and gradients to 1e-12; the member-wise closed
   form against an eigen-decomposition of each member's Hessian to 1e-12; the assembled matrix
   against dense algebra to 1e-13; the step-length filter between the two direct bounds.
2. The conditions against independent code: the 27 coefficients equal `whole_cell.py`'s, the
   corner ones equal the corner tetrahedra, the central pair equals `other_measures.py`'s.
3. The two paths held together: the six as cell conditions against the six as tetrahedra. At
   the same field and level: values, gradients, the assembled matrix and the right-hand side
   equal to 1e-12. End to end on the test fields: Newton counts within 2, L2 within 1e-4
   relative (rounding differences grow over the Newton steps: 6.7e-14 px to 1.2e-2 px on the
   trial's crops, with identical Newton counts).
4. End to end on synthetic folded 3D fields (several sizes and seeds; folds on the border; dz
   not 0; `start='multiscale'`; a slab run with two workers; a run cut by `budget`; a run with
   the multigrid forced (`small=0, mg_min=0`; `mg_min=1` alone leaves the small parts of a
   test-size field to the direct solve), so that the multigrid and `near` run there): every
   output under `'all'` has 0 under every test by the independent counts, and every accepted
   iterate has its smallest condition above TAU.
5. Compiled against NumPy path under `'all'` on small fields: both pass every test, L2 within
   1e-3 relative.
6. The refusals of 4.2, and a saved run resumed under the other `conditions`.
7. The six unchanged: the existing tests pass untouched; with the new start the baselines of
   the six come back bit for bit. Baselines follow the test file's convention: git-ignored
   `.npy` files under `benchmarks/output/feasible_side_2d/` of the main checkout (the tests
   run from its root; a test whose baseline is missing is skipped). The plan's first task
   writes them with the solver untouched (the tracked file is commit da7605c's): a few small
   synthetic 3D fields, and the crops that are present.
8. (Skipped without the git-ignored files) the 14 crops under `'all'`: every count 0, L2 within
   1e-3 relative of the trial's records. Inputs: `data/dvfs/crops_3d/*.npy` and
   `data/dvfs/testcases_3d/*_5x10x10.npy`. Records of the trial, in
   `benchmarks/output/feasible_side_tets_trial/` of the main checkout:
   `runs_cells_v2/<crop>_ac35.npy` and `.json` (the 35 conditions: the field; L2, Newton counts
   and every count) and `runs_c/<crop>_a6.npy` (the six, equal to da7605c's output bit for
   bit).

## 7. Acceptance at full size (nights)

Each run reports the counts under every test, the landmark residual from the existing reader,
time and memory, and the distance to the input **in three parts**: the first 24 planes, the
last 24, and the rest, each beside the same part of the same brain under the six. The
whole-volume L2 is printed too, but it does not compare two versions: on B0039 the first 24
planes hold 99 % of the sum of squares behind it, and their slabs stop at the step limit, not
at convergence (section 9.3).

0. B0039 under `'six'` with the built code and four workers: L2 8,955.204 as stored, and the
   stored field of the cohort run (da7605c; git-ignored, main checkout:
   `benchmarks/output/feasible_side_raw_full_b0039_da7605c/`) bit for bit. If the bits
   differ, that is explained before anything else runs.
1. B0039 under `'all'` with the built code: every count 0. Against the throwaway run of
   section 9: the L2 of each of the three parts within 1 % (the built kernels round
   differently, section 4.6; a larger difference is explained before the next brain runs);
   the time is reported beside its 2 h 55 min, which was measured while other programs loaded
   the machine, so a somewhat shorter run is expected.
2. The five other ordinary brains (B0032, B0049, B0053, B0200, B0213). At 2.5 to 3 hours a
   brain, two to three fit in a night: two to three nights.
3. B0304, the brain that needed `start='multiscale'` and 11.4 hours over two nights under the
   six. Under the 35 conditions that is 34 to 41 hours at the ratio measured on B0039: four
   to five nights. The user is asked before it is queued.

Then two decisions for the user: whether `'all'` becomes the 3D default, and what becomes of
the branch.

## 8. Risks and what is not known

- **Distance.** On the fold-dense crops the outputs are 14 % farther from the input than
  today's (median; 3 % to 47 %). On whole B0039, away from the first 24 planes: L2 18 %
  larger, and the median distance of a landmark from where the input put it 0.23 px against
  0.15 px (section 9.3). That is the price of the guarantee; it is nearly all paid already by
  the 16 tetrahedra (16 % and 0.22 px).
- **The first 24 to 48 planes.** The first 24 planes hold about 99 % of the sum of squares
  behind a whole brain's L2 (98.7 to 99.3 % by version), the slabs at the start of the
  volume run to the limit of 60 steps (under the 35 conditions at every level, under the six
  at every level but for one slab of the last), and from the second level on a level lasts
  as long as the first two slabs of the volume take one after the other, within 7 % (section
  9.4; the two slabs cover planes 0 to 35 or 0 to 47, by the level's partition). So the same
  few planes set the distance figure of a brain and a large part of its time, under the six
  as under the 35 conditions. Nothing here changes that: the step limit of those planes is
  an open item of the user's, apart from this build.
- **Time.** 2 h 55 min for B0039 with four workers was measured while other programs loaded
  the machine for two thirds of the run; about 2 h 35 to 2 h 40 min on a quiet machine is an
  estimate, and a rough one (section 9.2). Acceptance run 1 measures it again with the built
  code.
- **Memory.** Four workers held 29.8 GB at the peak (20.6 GB under 16 tetrahedra) and 9.7 GB
  stayed free on this PC. A slab of the first planes needs more than a typical one, so the
  number of workers must be chosen for the largest slab. On a machine with less free memory:
  fewer workers (the driver already tries a slab again when an allocation is refused; in
  the night no allocation was refused).
- **B0304.** Not expected to be quick; see 7.3.
- **A little more than needed.** A cell whose trilinear map is fold-free can still have a
  coefficient <= 0 (12 of 129,501 cells under 34 tetrahedra). The 35 conditions exclude such
  cells too. Accepted: it is what makes the guarantee checkable.
- **Two compiled paths.** Held together by test 3; the cost of not slowing down today's test.

## 9. Full size, measured (the night of 2026-12-10, throwaway code)

Everything here is raw B0039 (528 x 320 x 456 voxels; on input 967,234 cells fail the six),
slabs of 24 planes, this PC, the default settings. "The six" is today's solver (commit
da7605c); the other columns are throwaway copies of it that differ in the conditions only.
The counts are made by `other_measures.py` and `whole_cell.py`, which share no code with the
solver. Records: the ledger entries of 2026-12-10 22:23 and of 2026-12-11 00:18, 03:10,
03:13, 03:22, 03:32, 06:04 and 06:14; outputs under
`benchmarks/output/feasible_side_tets_night/` of the main checkout (git-ignored).

### 9.1 One slab, one worker (planes 252 to 275: a typical slab; quiet machine)

| | the six (today) | 16 tetrahedra | 34 tetrahedra | the 35 conditions |
|---|---|---|---|---|
| start | 4.9 s | 7.0 s | 10.6 s | 11.9 s |
| the four levels | 123 s | 185 s (1.50 x) | 331 s (2.69 x) | 354 s (2.88 x) |
| Newton steps | 107 | 96 | 98 | 94 |
| seconds a Newton step at the levels 0.05 / 0.01 / 0.002 / 0.0004 | 1.31 / 0.98 / 1.46 / 0.70 | 2.38 / 1.01 / 2.59 / 1.32 | 4.13 / 2.19 / 4.62 / 2.38 | 4.25 / 2.47 / 5.25 / 2.76 |
| L2 to the input | 141.25 | 162.61 (1.151 x) | 168.06 (1.190 x) | 164.29 (1.163 x) |
| largest working set | 2.1 GB | 2.1 GB | 2.9 GB | 2.8 GB |
| cells failing the six | 0 | 0 | 0 | 0 |
| voxels failing the usual check | 1,118 | 0 | 0 | 0 |
| cells failing the ten | 21,437 | 0 | 0 | 0 |
| cells whose trilinear map folds | 15,352 | 1,826 (all only inside) | 0 | 0 |
| smallest Bernstein coefficient | -22.01 | -6.22 | -2.26 | +0.0606 (the wall) |

The slab has 3,338,335 cells. The 34 tetrahedra pass the whole-cell test on it in fact, with
negative coefficients left (nothing guarantees it); the 35 conditions pass it by construction.
At the levels 0.01 and 0.0004 the driver solves this slab as two slabs of 12 planes (the
partition alternates between levels), so a step costs less there (about half under the
three added versions). The seconds a step: at the level 0.05 the slab's time over its
Newton steps; at the later levels the level's time, from the slabs' end times in the log,
over its Newton steps. The log prints whole seconds and tenths, and a later level has 10 to
24 steps here, so these figures are good to about 5 %.

### 9.2 A whole brain, four workers

| | the six (today) | 16 tetrahedra | 34 tetrahedra | the 35 conditions |
|---|---|---|---|---|
| start | 3.1 min | 4.3 min | 6.5 min | 6.8 min |
| whole run | 49 min | 87 min | 2 h 37 min (see below) | **2 h 55 min** (see below) |
| Newton steps | 2,707 | 2,332 | 2,240 | 2,302 |
| solver processes at the peak | 17.8 GB (today's start) | 20.6 GB | 23.7 GB | 29.8 GB |
| least free memory on the PC | 23.0 GB | 21.2 GB | 12.9 GB | 9.7 GB |
| allocations refused, pools rebuilt | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| cells failing the six | 0 | 0 | 0 | 0 |
| voxels failing the usual check | 23,413 | 0 | 0 | 0 |
| cells with a folded corner | 315,296 | 0 | 0 | 0 |
| cells failing the ten | 501,337 | 0 | 0 | 0 |
| cells whose trilinear map folds | 346,205 (30,909 only inside) | 38,756 (all only inside) | 1 (only inside) | **0** |
| cells the whole-cell test leaves undecided | 15 | 10 | 0 | 0 |
| smallest Bernstein coefficient | -55.94 | -18.91 | -2.32 | **+0.0606** (the wall) |

Under the 35 conditions all 76,491,415 cells are proven positive at the first look, none by
bisection. Under 34 tetrahedra one cell folds inside and 366 more are proven positive only
after bisection: tetrahedra do not guarantee the whole-cell test, and at full size they miss
it by one cell. The independent counts on a whole volume take about 6 minutes in one process
(the reader 0.6 min, the other measures 1.6 min, the whole-cell test 3.9 min).

**The time of the 35 conditions.** The run lasted from 23:59 to 02:55. Its first level (to
00:56) ran on a machine as quiet as in the 16 tetrahedra's run (total CPU 28 % against 29 %)
and took 1.40 times the 16 tetrahedra's first level (1.48 times in the median seconds a
Newton step of a slab). From 00:58 to the end other programs loaded the PC: its total CPU
read up to 96 %, above 60 % for 18 minutes between 00:58 and 01:30 (23 minutes in all). In
the stretches of the later levels where one single-threaded slab of this run was all that
was running it read 24 to 46 % on average (single readings from 17 to 71 %), where the 16
tetrahedra's run reads 14 to 15 % (single readings up to 18 %). The three later levels took
2.2 to 2.7 times the 16 tetrahedra's.

An estimate for a quiet machine. The start and the first level as measured: 56 min. A later
level lasts as long as two slabs take at 60 steps each (9.4, which names the six's one
exception), so between versions it scales with what a Newton step costs at that level, and
the one-slab clocks of 9.1 give that cost. Counted from the run under 34 tetrahedra, whose
later levels ran on a lightly loaded machine (below): a step of the 35 conditions costs
1.13, 1.14 and 1.16 times a step of the 34 tetrahedra at the levels 0.01, 0.002 and 0.0004,
which gives 2 h 40 min for the run (2 h 34 min with the ratio of the two whole one-slab
clocks, 1.07). Counted from the run under 16 tetrahedra, on a quiet machine: the factors are
2.5, 2.0 and 2.1, which gives 2 h 41 min. The one later level of the 35 conditions that ran
nearly undisturbed (0.002, total CPU 30 %) took 1.10 times the 34 tetrahedra's. The rule is
rough: tested on the 34 tetrahedra from the 16, it is 1 % off in the sum of the later
levels and 10 to 25 % off level by level, in both directions. **So about 2 h 35 to 2 h 40
min on a quiet machine. That is an estimate, and a rough one; 2 h 55 min is what was
measured.** (The first level of the 35 conditions took 0.8 of what the same rule gives from
the 16 tetrahedra. If that is a gain of the 35 conditions beside other slabs, and if it
holds in the later levels, the figure is about 2 h 30 min. It is one number, and it is not
counted on.) Either way the answer to "a night a brain" is no: two to three brains fit in a
night.

**The time of the 34 tetrahedra.** The run lasted from 03:04 to 05:41. Other programs loaded
the PC lightly through all of it: its total CPU read 35 % on average in the first level (28
and 29 % in the first levels of the two other runs) and 18 to 22 % on average in the
stretches of the later levels where one slab was all that was running. What that cost is
not known, so 2 h 37 min stands as measured. On a whole brain the 34 tetrahedra took about
what the 35 conditions are estimated to take on a quiet machine, although one slab alone is
7 % faster (9.1).

### 9.3 Distance to the input, in three parts

| | the six (today) | 16 tetrahedra | 34 tetrahedra | the 35 conditions |
|---|---|---|---|---|
| **first 24 planes**: L2 | 8,923.3 | 8,471.4 (0.95 x) | 7,788.4 (0.87 x) | 8,230.1 (0.92 x) |
| first 24 planes: landmark distance, median | 3.66 px | 3.97 px | 3.81 px | 3.88 px |
| **last 24 planes**: L2 | 215.5 | 241.3 (1.12 x) | 247.1 (1.15 x) | 243.0 (1.13 x) |
| last 24 planes: landmark distance, median | 0.39 px | 0.56 px | 0.60 px | 0.57 px |
| **the rest (planes 24 to 503)**: L2 | 724.1 | 837.2 (1.16 x) | 869.2 (1.20 x) | 854.1 (1.18 x) |
| the rest: landmark distance, median / 95th percentile | 0.146 / 1.94 px | 0.219 / 2.38 px | 0.247 / 2.49 px | 0.230 / 2.42 px |
| the rest: largest move of a voxel | 19.4 px | 20.3 px | 21.4 px | 21.2 px |
| the rest: voxels moved more than 0.5 px | 0.32 % | 0.40 % | 0.42 % | 0.41 % |
| whole volume: L2 | 8,955.2 | 8,516.0 | 7,840.6 | 8,277.8 |
| whole volume: landmark distance, median / 95th / within 10 px | 0.153 / 2.10 px / 99.91 % | 0.230 / 2.56 px / 99.90 % | 0.258 / 2.67 px / 99.90 % | 0.241 / 2.60 px / 99.90 % |

"Landmark distance" is how far a landmark of the input ends from where the input put it
(438,317 landmarks; the reader only reads them). The whole-volume L2 is lower under every
added set of conditions than under the six, and that is not a gain: the first 24 planes hold
99 % of the sum of squares, and their slabs stop at the step limit, so what they report is
where the limit left them and not a converged answer. The same holds for planes 24 to 47 (L2
164 under the six, 218 under 16 tetrahedra, 253 under 34, 254 under the 35 conditions). From
plane 48 on, every band of 24 planes is 13 to 19 % farther under the 35 conditions than under
the six: about 1 % farther than under the 16 tetrahedra and about 2 % nearer than under the
34 (which are 15 to 21 % farther than the six).

### 9.4 Where the time goes

From the second level on, a level lasts as long as the first two slabs of the volume take
one after the other (they are neighbours, so they run in different rounds of a level; they
cover planes 0 to 35 at the levels 0.01 and 0.0004 and planes 0 to 47 at the level 0.002),
each to the limit of 60 steps but for one slab of the six at the last level:

| level | the six: the two slabs / the level | 16 tetrahedra | 34 tetrahedra | the 35 conditions |
|---|---|---|---|---|
| 0.01 | 304 + 350 = 654 s / 673 s | 468 + 580 = 1,048 / 1,062 s | 830 + 1,014 = 1,844 / 1,853 s | 1,239 + 1,478 = 2,717 / 2,728 s |
| 0.002 | 322 + 152 = 474 / 491 s | 615 + 314 = 929 / 938 s | 1,252 + 623 = 1,875 / 1,885 s | 1,491 + 578 = 2,069 / 2,081 s |
| 0.0004 | 119 + 221 = 340 / 362 s | 369 + 469 = 838 / 857 s | 784 + 935 = 1,719 / 1,728 s | 1,080 + 1,214 = 2,294 / 2,308 s |

The two slabs add up to the level's time within 4 % in eleven of the twelve cases and within
7 % in the twelfth (the six at 0.0004). In these three levels one slab runs alone for 21 %
(the six), 30 % (16 tetrahedra), 38 % (34 tetrahedra) and 39 % (the 35 conditions; a
disturbed run, so the least certain of the four) of the time. These shares come from a
replay of the pool from the slabs' own times
(`feasible-side-scripts/tets_trial/night_read.py busy`), which gives the times of these
levels within 4 %; in the first level four slabs run side by side most of the time and the
replay is rougher (up to 19 % off). No allocation was refused and no pool was rebuilt in
any of the four runs (for the six: its log has none of the lines its code prints when that
happens). Threads inside a slab were measured on 2026-12-03 and dropped
(the ledger's reading TH: no gain beside three other slabs; 11 to 20 % for a slab that runs
alone); nothing in this design depends on them.

## 10. Left to the builder

Names inside the module; how the solver's functions reach the mesh's kernels; the synthetic
test fields; the layout of the kernels. Not left to the builder: the 35 conditions and their
wall, the option's name and values, the refusals, bit-for-bit behaviour under `'six'`, the
tolerances of sections 4.6 and 6.
