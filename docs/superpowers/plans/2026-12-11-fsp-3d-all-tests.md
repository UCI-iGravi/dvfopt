# FSP in 3D that passes every fold test (`conditions='all'`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

Status: APPROVED by the user on 2026-12-11 ("Sure will this give us full 0 folding cells")
together with the design, and carried out task by task from that day. Two additions from the
check of the plan before the first task: Task 1 also runs the existing tests (the state the
build starts from), and Task 4 tests the refusal of a field of 2^31 voxels or more.

**Goal:** The FSP solver gets an option `conditions='all'` that enforces 35 conditions a cell,
so that a corrected 3D field passes the six, the ten, the usual check and the whole-cell test
by construction, while `conditions='six'` (the default) stays today's behaviour to the bit.

**Architecture:** Everything stays in the one solver file. A second 3D mesh class `MeshCell`
(8 vertex slots a condition, 27 matrix slots a vertex) sits beside `Mesh3`, which is not
edited; the tables of the 35 conditions are generated at import; compiled kernels for the cell
element are ported from the trial's record files; the solver's module-level functions choose
the kernels by the mesh's type. The start gets a form that keeps no value per condition. The
command line counts every test with the two independent scripts at the end of a run.

**Tech Stack:** Python 3.12 (the `.venv` of the main checkout), NumPy, SciPy sparse, numba
(optional: `FSP_COMPILED=0` is the NumPy reference path), pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-10-fsp-3d-all-tests-design.md` (the binding
authority; section numbers below are its sections).

## Global Constraints

Where things are:

- Worktree `C:/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d`, branch `research/fsp-2d`,
  local only. Never push. Never touch another branch. Commit after every task.
- `S` = `docs/superpowers/notes/feasible-side-scripts` in the worktree. A task edits only the
  files its **Files** block names, all in `S`: `fsp_local.py`, `other_measures.py`,
  `whole_cell.py`, and the new `six_baselines.py` and `test_fsp_cells.py`.
- Nothing under `dvfopt/`, `benchmarks/` or `tests/` changes. `test_fsp_scripts.py`,
  `test_compare_garanzha_2d.py` and `test_garanzha2d.py` are NOT edited and must pass (192
  tests). Where "the existing tests pass unchanged" and convenience collide, the tests win.
- `class Mesh3` and the existing compiled kernels are not edited: not their code, their
  attributes, their orderings or their argument lists.
- `S/tets_trial/` (`cell_mesh.py`, `cell_kernels.py`, `make_tets_c.py`) is the source to port.
  It is a record: never imported by the solver or the tests, never edited.
- Python, pytest and ruff run from the ROOT OF THE MAIN CHECKOUT with its `.venv` (the test
  files find their data and baselines by paths relative to that root):

```bash
cd /c/Users/Andy/Documents/GitHub/UCI-iGravi/deformation-field-processing
PY=.venv/Scripts/python.exe
S=C:/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d/docs/superpowers/notes/feasible-side-scripts
$PY -m pytest "$S/test_fsp_cells.py" -q -p no:cacheprovider            # NEW: the new tests
$PY -m pytest "$S/test_fsp_scripts.py" "$S/test_compare_garanzha_2d.py" "$S/test_garanzha2d.py" \
    -q -p no:cacheprovider                                             # OLD: 192 passed, about 4 min
FSP_CROPS=1 $PY -m pytest "$S/test_fsp_cells.py" -q -k crops -p no:cacheprovider   # CROPS: about 5 min
$PY -m ruff check FILES && $PY -m ruff format --check FILES            # RUFF, on the files of the task
LC_ALL=C grep -n '[^ -~]' FILES                                        # ASCII: must print nothing
```

  Do not set any thread variable. Every task ends with NEW, OLD, RUFF and ASCII, then the
  commit; a task that says so also runs CROPS.

What must hold:

- Under `conditions='six'` every output is today's, bit for bit. If a baseline of the six does
  not come back bit for bit: STOP and report BLOCKED with the case and the size of the
  difference. No baseline is replaced and no test is loosened (section 4.4).
- The 35 conditions, their order and their wall are fixed: 27 Bernstein coefficients in C
  order of (lz, ly, lx); then the six in the order of `TETS`; then the central pair on corners
  (1, 2, 4, 7) and (0, 3, 5, 6). Every condition is 1/6 on an undeformed cell and must stay
  above `TAU = 0.0101` (section 4.1).
- The option is `conditions='six'` (default) or `conditions='all'`; no other name or value
  (section 4.2). No setting tuned on the brains becomes a default.
- No new dependency. numba stays optional: with `FSP_COMPILED=0` the 35 conditions must run on
  small fields.
- Code and comments in plain ASCII. `ruff check` and `ruff format --check` pass on every file
  a task adds or edits.
- DVF only: nothing reads or edits a correspondence file.
- Wording, in comments, docstrings, log lines and messages: a 3D result is never called
  "fold-free" or "0 folds" without the tests named. Say "passes the six, the ten, the usual
  check and the whole-cell test".
- Light work only: the tests run on small fields and the 14 crops. Nothing in the tasks runs a
  whole volume (those are nights, see "After the tasks").
- Edit with the editing tool; never rewrite a file from a shell command. Commit messages end
  with the line `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.
- Tolerances (sections 4.6 and 6): values and gradients against the reference 1e-12; the
  member-wise curvature against an eigen-decomposition 1e-12; the assembled matrix against
  dense algebra 1e-13 times the largest entry (at least 1); the six as cells against the six
  as tetrahedra 1e-12 at one field, and end to end Newton counts within 2 and L2 within 1e-4
  relative; compiled against NumPy path under `'all'` L2 within 1e-3 relative; the crops under
  `'all'` L2 within 1e-3 relative of the trial's records.

## Review Focus

Inputs and conditions the spec implies and a person will meet; each has its test in the task
that owns the code:

1. A grid with fewer than 3 voxels along y or x under `'all'` (the 27 matrix slots of a vertex
   would coincide): a `ValueError` that names the shape, before any work. One layer of cells
   (D = 2) works. (Task 8)
2. `init=` under `'all'` with a field that passes the six only (what continuing an old result
   would do): a `ValueError` that names the conditions; nothing is returned. (Task 8)
3. Resume across the option: a saved run continued under the other value is refused, also
   when only its start is saved; a record from before the option existed is `'six'`. (Task 9)
4. The result's file held open by another program at the end of a run under `'all'`: the
   counts are made on the file that holds the result and recorded; a failed count (status 4)
   wins over "held" (status 3). (Task 9)
5. A field that already passes every test (most of a clean volume): it comes back as it went
   in, bit for bit. (Task 8)

## File structure

| File (in `S`) | Change | Responsibility |
|---|---|---|
| `six_baselines.py` | new | writes the baselines of the six from the solver as it is before the build |
| `test_fsp_cells.py` | new | every new test; the existing test file is not touched |
| `other_measures.py`, `whole_cell.py` | edit | return what they print; an entry that takes an array; ruff-clean |
| `fsp_local.py` | edit | tables, `MeshCell`, cell kernels, the start, `conditions=`, the command line |

Order inside `fsp_local.py`: new kernels go at the end of the existing `if njit:` block; the
tables and `class MeshCell` go after `class Mesh2`; module functions stay where they are.

---

### Task 1: Baselines of the six, written by the untouched solver

**Files:**
- Create: `S/six_baselines.py`
- Create: `S/test_fsp_cells.py`

**Interfaces:**
- Produces (in `six_baselines.py`, imported by the tests as `sb`): `OUT`
  (`Path('benchmarks/output/feasible_side_2d')`), `noise(shape, seed, sigma=0.6)`,
  `CROP_FILES` (name -> path of the 14 crops that are present), `crop(name)`, `CASES`
  (name -> function without arguments that returns a field).
- Produces (in `test_fsp_cells.py`): `TRIAL`, the markers `compiled_only` and `crops`.

- [ ] **Step 1: Write `six_baselines.py`**

```python
"""Baselines of the six for test_fsp_cells.py: the outputs of fsp_local.py as it is BEFORE
conditions='all' is built (CODE 045f8c4d9c0d, compiled path). Run once, from the root of the
main checkout:  .venv/Scripts/python.exe <this file>   An existing baseline is never replaced."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fsp_local as fl

OUT = Path('benchmarks/output/feasible_side_2d')
CROP_FILES = {
    p.stem.replace('_5x10x10', ''): p
    for p in [
        *sorted(Path('data/dvfs/crops_3d').glob('*.npy')),
        *sorted(Path('data/dvfs/testcases_3d').glob('*_5x10x10.npy')),
    ]
    if p.stem != 'slab_240_288'
}


def noise(shape, seed, sigma=0.6):
    return np.random.default_rng(seed).normal(0, sigma, shape)


def crop(name):
    return np.load(CROP_FILES[name]).astype(np.float64)


def _dz0():
    f = noise((3, 8, 10, 9), 2)
    f[0] = 0.0
    return f


CASES = {
    'direct': lambda: fl.fsp_local(noise((3, 10, 12, 11), 1), log=None),
    'direct_dz0': lambda: fl.fsp_local(_dz0(), log=None),
    'direct_ms': lambda: fl.fsp_local(noise((3, 10, 12, 11), 3), start='multiscale', log=None),
    'start': lambda: fl.fsp_local(noise((3, 12, 14, 13), 4), mus=(), log=None),
    'start_ms': lambda: fl.fsp_local(
        noise((3, 12, 14, 13), 4), mus=(), start='multiscale', log=None
    ),
    'start_rough': lambda: fl.fsp_local(noise((3, 9, 10, 11), 5, 2.5), mus=(), log=None),
    'slabs': lambda: fl.fsp_slabs(noise((3, 14, 9, 10), 7), 6, log=None),
    'slabs_ms': lambda: fl.fsp_slabs(noise((3, 14, 9, 10), 7), 6, start='multiscale', log=None),
    **{f'start_{n}': (lambda n=n: fl.fsp_local(crop(n), mus=(), log=None)) for n in CROP_FILES},
    **{
        f'start_ms_{n}': (lambda n=n: fl.fsp_local(crop(n), mus=(), start='multiscale', log=None))
        for n in CROP_FILES
    },
}

if __name__ == '__main__':
    assert fl.CODE == '045f8c4d9c0d' and fl.COMPILED, (fl.CODE, fl.COMPILED)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, case in CASES.items():
        path = OUT / f'cells_six_{name}.npy'
        if path.exists():
            print('kept   ', path)
        else:
            np.save(path, case())
            print('written', path)
```

- [ ] **Step 2: Write the baselines**

Run: `$PY "$S/six_baselines.py"`
Expected: 36 lines `written ...cells_six_<name>.npy` (8 synthetic cases and 2 x 14 crops), no
assertion. If it prints fewer crop lines, the crops are not on this machine: report it.

- [ ] **Step 3: Write `test_fsp_cells.py` with the two tests of the six**

```python
"""Tests of conditions='all' (the 35 conditions a cell) and of what must not change under
conditions='six'. Run from the root of the main checkout, as test_fsp_scripts.py."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import fsp_local as fl
import six_baselines as sb

TRIAL = Path('benchmarks/output/feasible_side_tets_trial')
compiled_only = pytest.mark.skipif(not fl.COMPILED, reason='needs numba (the compiled path)')
crops = pytest.mark.skipif(
    os.environ.get('FSP_CROPS') != '1', reason='FSP_CROPS=1 runs the 14 crops (about 5 minutes)'
)


@compiled_only
@pytest.mark.parametrize('name', sorted(sb.CASES))
def test_the_six_give_their_baselines_bit_for_bit(name):
    path = sb.OUT / f'cells_six_{name}.npy'
    if not path.exists():
        pytest.skip(f'no baseline {path}')
    np.testing.assert_array_equal(sb.CASES[name](), np.load(path))


@crops
@compiled_only
@pytest.mark.parametrize('name', sorted(sb.CROP_FILES))
def test_the_six_give_the_trial_records_on_the_crops(name):
    want = TRIAL / 'runs_c' / f'{name}_a6.npy'
    if not want.exists():
        pytest.skip(f'no record {want}')
    np.testing.assert_array_equal(fl.fsp_local(sb.crop(name), log=None), np.load(want))
```

(Imports after the `sys.path` line need no `noqa`: ruff allows them, as in
`test_fsp_scripts.py`.)

- [ ] **Step 4: Run NEW and CROPS**

Expected: NEW 36 passed (or the count of baselines written), CROPS 14 passed: the records
`runs_c/<crop>_a6.npy` are the untouched solver's outputs, bit for bit.

- [ ] **Step 5: OLD (192 passed: the state the build starts from), RUFF and ASCII on the two
  new files, then commit**

```bash
cd /c/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d
git add docs/superpowers/notes/feasible-side-scripts/six_baselines.py \
        docs/superpowers/notes/feasible-side-scripts/test_fsp_cells.py
git commit -m "FSP 3D, all tests: baselines of the six from the untouched solver"
```

### Task 2: The counting scripts return what they print

**Files:**
- Modify: `S/other_measures.py` (the function `run`), `S/whole_cell.py` (the function `run`)
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Produces: `other_measures.measure(f, layers=12) -> (tot, mins)`: `f` an array or memory map
  of shape (3, D, H, W); `tot` the dict of the eight counts and `mins` the dict of the four
  smallest values, exactly as `run` builds them today (keys `cd_nonpos, cd_lt001,
  kuhn_nonpos, kuhn_lt001, corner_cells, corner_dets, central_cells, ten_cells` and `cd, kuhn,
  corner, central`).
- Produces: `whole_cell.count(f, layers=6, depth=6) -> (n, lo)`: `n` the dict with keys
  `pos0, pos_bis, fold_corner, fold_inside, und`, `lo` the smallest Bernstein coefficient.
- `run(path, ...)` of each script loads the path as a memory map, calls the new function,
  prints today's lines unchanged and returns what the new function returned.
- What the scripts compute does not change, and they import nothing from `fsp_local.py`.

- [ ] **Step 1: Write the failing test** (the numbers are today's printed output for this field)

```python
def test_the_counting_scripts_return_what_they_print(tmp_path, capsys):
    import other_measures as om
    import whole_cell as wc

    f = np.random.default_rng(5).normal(0, 0.45, (3, 7, 8, 9))
    tot, mins = om.measure(f)
    assert tot == dict(
        cd_nonpos=25, cd_lt001=27, kuhn_nonpos=231, kuhn_lt001=233,
        corner_cells=264, corner_dets=522, central_cells=47, ten_cells=267,
    )  # fmt: skip
    assert mins == pytest.approx(
        dict(cd=-3.2056, kuhn=-4.18653, corner=-5.0510, central=-1.3972), abs=6e-5
    )
    n, lo = wc.count(f)
    assert n == dict(pos0=52, pos_bis=17, fold_corner=264, fold_inside=3, und=0)
    assert lo == pytest.approx(-5.0510, abs=6e-5)
    np.save(tmp_path / 'f.npy', f)
    assert om.run(str(tmp_path / 'f.npy')) == (tot, mins)
    assert wc.run(str(tmp_path / 'f.npy')) == (n, lo)
    out = capsys.readouterr().out
    for line in (
        '  central-difference Jacobian: 25 voxels <= 0, 27 below 0.01, min -3.2056 (of 504 voxels)',
        '  Kuhn 6 tets (the certificate): 231 cells <= 0, 233 below 0.01, min -4.18653 (of 336 cells)',
        '  8 corner Jacobians: 264 cells with one <= 0 (78.57143 %), 522 determinants <= 0, min -5.0510',
        '  2 central tets: 47 cells with one <= 0, min -1.3972',
        '  any of the ten (corners + central): 267 cells (79.46429 %)',
        '  proven positive on the whole cell: 69 (52 at once, 17 after bisection)',
        '  folded (a point with Jacobian <= 0): 267 (79.46429 %): 264 at a corner, 3 only inside the cell',
        '  undecided: 0; smallest Bernstein coefficient -5.0510',
    ):
        assert line in out, line
    om.selfcheck()
    wc.selfcheck()
```

- [ ] **Step 2: Run it** - Expected: FAIL, `module 'other_measures' has no attribute 'measure'`.
- [ ] **Step 3: Split `run` in both scripts as the Interfaces say**, then make both files pass
  RUFF (today: 11 printf-style formats, 2 import orders, 1 list concatenation, and the
  formatter's layout). The printed text must not change by a character.
- [ ] **Step 4: Run NEW** - Expected: PASS. Run both scripts' own self-checks once from the
  main checkout root: `$PY "$S/other_measures.py"` and `$PY "$S/whole_cell.py"` print
  `self-check ok`.
- [ ] **Step 5: OLD, RUFF, ASCII, commit** (`FSP 3D, all tests: the counting scripts return
  their counts and take an array`).

### Task 3: A start that keeps no value per tetrahedron (the six)

**Files:**
- Modify: `S/fsp_local.py`: the `if njit:` block (two kernels), `inflate`, the start block of
  `fsp_local` (from `vol = np.full(...)` to the `phase 0` log line)
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Produces: kernel `_inflate_lazy(u, d, alpha, ut, ch, s_lim, tau, D, H, W, tet_off, edge0,
  sign)`: `_inflate_loop` without `vol` and `v_try`. A trial value `v` objects when
  `v - tau < s_lim` and `v - tau < min(value at u - tau, s_lim)`; the value at `u` is computed
  only then, with `_tet_vol`. Source: the first text swap of `S/tets_trial/make_tets_c.py`.
- Produces: kernel `_min_vol(U, D, H, W, tet_off, edge0, sign) -> float`: the smallest volume
  of the mesh under U, by `_tet_vol`, with no array (the second swap there).
- Produces: `min_vol(mesh, U) -> float`: the smallest value over all simplices of the mesh
  under the displacement U ((n, dim), C-contiguous). `Mesh3` on the compiled path: `_min_vol`;
  everything else: `vols_ids_into` on chunks of 3,000,000 ids.
- Changes: `inflate(mesh, u, u_in, vol, s_lim, ...)` accepts `vol=None` on the compiled 3D
  path and then makes no array per simplex (no `v_try` either); elsewhere `vol=None` raises
  `ValueError('vol=None needs the compiled 3D path')`. With a `vol` array it is today's code,
  line for line (`_inflate_loop` is not edited and is still called then).
- Changes: `fsp_local` runs the start without values exactly when
  `COMPILED and mesh.dim == 3 and init is None and not len(mus)` (the start alone: what the
  slab driver runs on a whole volume). Then `vol` is `None` and the `phase 0` log line takes
  its `min=` from `min_vol(mesh, u)`. When levels follow in the same call, nothing changes.

Why this is safe for the six (section 4.4): the start never lets a tetrahedron end under its
slack limit, so the stored value never decides an objection.

- [ ] **Step 1: Write the failing tests**

```python
@compiled_only
@pytest.mark.parametrize('start', ['identity', 'multiscale'])
def test_the_start_alone_keeps_no_value_per_tetrahedron(monkeypatch, start):
    phi = sb.noise((3, 9, 10, 11), 5, 2.5)
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want = fl.fsp_local(phi, mus=(), start=start, log=None)

    def stored(*a):
        raise AssertionError('the start alone kept a value per tetrahedron')

    monkeypatch.setattr(fl, '_inflate_loop', stored)
    lines = []
    got = fl.fsp_local(phi, mus=(), start=start, log=lines.append)
    np.testing.assert_array_equal(got, want)
    assert 'min=+' in lines[0]


@compiled_only
def test_inflate_without_values_moves_the_vertices_as_with_them(monkeypatch):
    phi = sb.noise((3, 6, 7, 8), 3, 2.5)
    mesh = fl.Mesh3(phi.shape[1:])
    u_in = phi.reshape(3, mesh.n).T.copy()
    ua, ub = np.zeros_like(u_in), np.zeros_like(u_in)
    vol = np.full(mesh.n_simp, mesh.rest)
    # the second call starts from a state that is not the identity
    for target in (0.5 * u_in, u_in):
        pa = fl.inflate(mesh, ua, target, vol, 0.5 * mesh.s_hat)
        pb = fl.inflate(mesh, ub, target, None, 0.5 * mesh.s_hat)
        assert pa == pb
        np.testing.assert_array_equal(ua, ub)
    every = fl.vols_ids_into(mesh, ub, np.arange(mesh.n_simp), np.empty(mesh.n_simp))
    assert fl.min_vol(mesh, ub) == every.min() > fl.TAU
    monkeypatch.setattr(fl, 'COMPILED', False)
    assert fl.min_vol(mesh, ub) == pytest.approx(every.min(), abs=1e-14)
    with pytest.raises(ValueError, match='vol=None'):
        fl.inflate(mesh, ua, u_in, None, 0.5 * mesh.s_hat)
```

- [ ] **Step 2: Run them** - Expected: FAIL (`_inflate_loop` is called; `min_vol` missing).
- [ ] **Step 3: Implement the Interfaces above.**
- [ ] **Step 4: Run NEW** - Expected: PASS, and every `test_the_six_give_their_baselines`
  case passes: `start`, `start_ms`, `start_rough`, `slabs`, `slabs_ms` and the 28 crop starts
  now run the new start. A failure there is the STOP of the Global Constraints.
- [ ] **Step 5: OLD (192 passed, `test_the_compiled_start_loop_is_the_numpy_loop` among them),
  CROPS, RUFF, ASCII, commit** (`FSP 3D, all tests: the start alone keeps no value per
  tetrahedron`).

### Task 4: The 35 conditions and the cell mesh (NumPy reference)

**Files:**
- Modify: `S/fsp_local.py` (after `class Mesh2`)
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Produces: `cell_conditions(which) -> (conds, edges)` for `which` in `('all', 'six')`.
  `edges`: a list of corner pairs `(a, b)`, the vector from corner a to corner b; the 12 axis
  edges first (4 along z, 4 along y, 4 along x, as `ZE + YE + XE` of
  `tets_trial/cell_kernels.py`), then, for `'all'`, the three own edges of each central
  tetrahedron from its first corner. `conds`: a list of conditions; a condition is a list of
  members `(w, (e1, e2, e3))` with edges by index, and its value is the sum of
  `w * det(e1, e2, e3) / 6`. Source: `_make_kinds` there (`'c35'` and `'c6'`).
- Produces: `CELL_ALL = cell_conditions('all')` (35 conditions, 72 members, 18 edges, in the
  order of the Global Constraints) and `CELL_SIX = cell_conditions('six')` (the six of `TETS`
  as cell conditions). Asserts at import: 35 conditions; every condition of both tables is
  1/6 on the undeformed cell; each of the 64 determinants of axis edges is a member of exactly
  one Bernstein coefficient.
- Produces: `class MeshCell`, a sibling of `Mesh3`:
  - class attributes `dim, nv, rest = 3, 8, 1 / 6`; `s_hat, tol, refine, hold, mg, near` equal
    to `Mesh3`'s; `wide = 0.0`; `pairs = None`.
  - `MeshCell(shape, table=None)`: `table=None` reads the module's `CELL_ALL` when called.
    Raises `ValueError` when H or W is below 3 (message: `conditions='all' needs at least 3
    voxels along y and x (the field has {H} x {W}): the 27 matrix slots of a vertex would
    coincide`) and when `D * H * W >= 2**31` (message: `conditions='all' handles fields of
    fewer than 2**31 voxels`). Both checks are the first statements of `__init__`: nothing
    is allocated for a shape that is refused.
  - attributes `shape, n, table, nq` (conditions a cell), `n_simp = nq * cells`, `off` ((8,)
    id offsets of the corners), `kind_off` ((nq, 8): id offset of each vertex slot; a corner a
    condition does not use holds, in its slot, the offset of the lowest corner it does use),
    `koff0 = kind_off[:, 0]`, `slot_off` ((27,) ascending id offsets between two corners of a
    cell; asserted 27), `slot` ((8, 8): the slot of corner j as seen from corner i).
  - simplex id = cell * nq + kind, cell id as in `Mesh3`.
  - `simplices(tid) -> (tv, kind)`: (m, 8) `int32` vertex ids and (m,) `int8` kinds.
  - `touching(verts)` and `chunks(verts, size=3_000_000)` as `Mesh3`'s.
  - `vols(U, tv, kind) -> (m,)`; `vols_grads(U, tv, kind) -> (m,), (m, 8, 3)` (zero on an
    unused slot); `vols_hess(U, tv, kind) -> (m, 24, 24)`, index = slot * 3 + component.
  - `psd_hess(U, tv, kind, w1) -> (m, 24, 24)`: per simplex the sum over its members of the
    positive semi-definite part of `w1 * w / 6 * Hess det(e1, e2, e3)` (section 4.3; any way
    that equals an eigen-decomposition of each member's 24 x 24 Hessian to 1e-12).
- Source for the NumPy methods: `make_mesh` of `tets_trial/cell_mesh.py`.

- [ ] **Step 1: Write the failing tests** (helpers first; they are used by later tasks too)

```python
def _cells(shape=(4, 5, 6), seed=3, sigma=0.4, table=None):
    """A displaced grid and every condition of its cell mesh: u, U, mesh, ids, tv, kind."""
    u = sb.noise((3, *shape), seed, sigma)
    mesh = fl.MeshCell(shape, table)
    ids = np.arange(mesh.n_simp)
    return (u, u.reshape(3, -1).T.copy(), mesh, ids, *mesh.simplices(ids))


def _member_hess(U, mesh, v0, w, trio):
    """Hessian (24 x 24) of w / 6 * det(e1, e2, e3) in the displacements of the 8 corners of
    the cell with base vertex v0, written out from the definition."""
    edges = mesh.table[1]
    E = [
        fl.CORNER[b] - fl.CORNER[a] + (U[v0 + mesh.off[b]] - U[v0 + mesh.off[a]])
        for a, b in (edges[g] for g in trio)
    ]

    def skew(a):
        return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

    s1, s2, s3 = (skew(e) for e in E)
    o, c = np.zeros((3, 3)), w / 6.0
    He = np.block([[o, -c * s3, c * s2], [c * s3, o, -c * s1], [-c * s2, c * s1, o]])
    dm = np.zeros((8, 3))
    for e, g in enumerate(trio):
        a, b = edges[g]
        dm[a, e] -= 1.0
        dm[b, e] += 1.0
    K = np.kron(dm, np.eye(3))
    return K @ He @ K.T


def _psd_reference(U, mesh, tv, kind, w1):
    """Per simplex: the sum over its members of the positive semi-definite part of w1 times
    the member's Hessian, by eigen-decomposition (24 x 24, by corner)."""
    out = np.zeros((len(kind), 24, 24))
    for t, q in enumerate(kind):
        v0 = tv[t, 0] - mesh.koff0[q]
        for w, trio in mesh.table[0][q]:
            lam, Q = np.linalg.eigh(w1[t] * _member_hess(U, mesh, v0, w, trio))
            out[t] += (Q * np.maximum(lam, 0.0)) @ Q.T
    return out


def test_the_35_conditions_are_the_tests_of_the_independent_code(monkeypatch):
    import other_measures as om
    import whole_cell as wc

    from dvfopt.jacobian.tetrahedron_sign import _voxel_corner_positions, six_tet_min_volume_3d

    monkeypatch.setattr(fl, 'COMPILED', False)
    u, U, mesh, ids, tv, kind = _cells()
    ncell = 3 * 4 * 5
    assert (mesh.nq, mesh.n_simp, mesh.slot_off.size) == (35, 35 * ncell, 27)
    assert (tv.dtype, kind.dtype) == (np.int32, np.int8)
    v = mesh.vols(U, tv, kind).reshape(ncell, 35)
    pos = _voxel_corner_positions(u[0], u[1], u[2]).reshape(8, 3, -1)
    B = wc.to_bernstein(wc.jac_values(pos)).reshape(27, ncell).T
    assert np.abs(6.0 * v[:, :27] - B).max() < 1e-12  # the 27 coefficients
    kuhn, cmin, _nbad, cen = om.cell_measures(u[0], u[1], u[2])
    corner = [9 * a + 3 * b + c for a in (0, 2) for b in (0, 2) for c in (0, 2)]
    assert np.abs(6.0 * v[:, corner].min(1) - cmin.ravel()).max() < 1e-12  # the 8 corners
    assert np.abs(6.0 * v[:, 27:33].min(1) - kuhn.ravel()).max() < 1e-12  # the six
    assert np.abs(v[:, 27:33].min(1) - six_tet_min_volume_3d(u).ravel()).max() < 1e-12
    assert np.abs(6.0 * v[:, 33:].min(1) - cen.ravel()).max() < 1e-12  # the central pair
    assert np.abs(mesh.vols(np.zeros_like(U), tv, kind) - 1 / 6).max() < 1e-15
    six = fl.MeshCell((4, 5, 6), fl.CELL_SIX)
    tv6, k6 = six.simplices(np.arange(six.n_simp))
    assert six.nq == 6 and all(len(set(r)) == 4 for r in tv6.tolist())
    assert np.abs(six.vols(U, tv6, k6) - v[:, 27:33].ravel()).max() < 1e-12


def test_the_cell_reference_has_the_derivatives_of_its_values(monkeypatch):
    monkeypatch.setattr(fl, 'COMPILED', False)
    u, U, mesh, ids, tv, kind = _cells()
    rng = np.random.default_rng(0)
    rows = np.unique(np.concatenate([rng.choice(ids.size, 40, replace=False), np.arange(35)]))
    tv, kind = tv[rows], kind[rows]
    _v, g = mesh.vols_grads(U, tv, kind)
    Hs = mesh.vols_hess(U, tv, kind)
    assert np.abs(Hs - Hs.transpose(0, 2, 1)).max() < 1e-14
    h = 1e-5
    for r in range(rows.size):
        one = slice(r, r + 1)
        for vid in np.unique(tv[r]):
            same = np.flatnonzero(tv[r] == vid)  # the slots that hold this vertex add up
            for p in range(3):
                Up, Um = U.copy(), U.copy()
                Up[vid, p] += h
                Um[vid, p] -= h
                fd = (mesh.vols(Up, tv[one], kind[one]) - mesh.vols(Um, tv[one], kind[one]))[0]
                assert abs(fd / (2 * h) - g[r, same, p].sum()) < 1e-8
                gp = mesh.vols_grads(Up, tv[one], kind[one])[1][0]
                gm = mesh.vols_grads(Um, tv[one], kind[one])[1][0]
                fdh = ((gp - gm) / (2 * h)).ravel()
                assert np.abs(fdh - Hs[r][:, 3 * same + p].sum(1)).max() < 1e-7
    w1 = np.where(np.arange(rows.size) % 2, 0.4, -0.7)
    P = mesh.psd_hess(U, tv, kind, w1)
    assert np.abs(P - _psd_reference(U, mesh, tv, kind, w1)).max() < 1e-12


def test_a_thin_grid_has_no_cell_mesh():
    for shape in ((6, 2, 8), (6, 7, 2)):
        with pytest.raises(ValueError, match=r"conditions='all'.*3 voxels"):
            fl.MeshCell(shape)
    assert fl.MeshCell((2, 3, 3)).n_simp == 35 * 4  # one layer of cells is a mesh
    with pytest.raises(ValueError, match=r'2\*\*31'):
        fl.MeshCell((2048, 1024, 1024))  # refused before anything is allocated
```

- [ ] **Step 2: Run them** - Expected: FAIL, `module 'fsp_local' has no attribute 'MeshCell'`.
- [ ] **Step 3: Implement the Interfaces above** (NumPy only in this task).
- [ ] **Step 4: Run NEW** - Expected: PASS.
- [ ] **Step 5: OLD, RUFF, ASCII, commit** (`FSP 3D, all tests: the 35 conditions as tables and
  the cell mesh, NumPy reference`).

### Task 5: Compiled values, gradients, vertex table, regions

**Files:**
- Modify: `S/fsp_local.py`: the `if njit:` block; `MeshCell`; `vols_into`, `vols_ids_into`,
  `regions`, `min_vol`
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Consumes: `MeshCell`, `CELL_ALL`, `CELL_SIX`, `min_vol` (Tasks 3, 4).
- Produces: `MeshCell.T`, the tuple of tables the kernels read, built in `__init__` from
  `self.table` (port of `_tables` in `tets_trial/cell_kernels.py`; the same 15 entries in the
  same order).
- Produces, inside `if njit:`, under the names and argument lists they have in
  `tets_trial/cell_kernels.py`: `_kval`, `_cell_vals`, `_cvals_rows`, `_cvals_ids`,
  `_cmin_vol`, `_cgrads`, `_csimplices`, `_uf_tv`.
- Changes, for a `MeshCell` when `COMPILED` is true at the call: `mesh.simplices` uses
  `_csimplices`; `mesh.vols` and `vols_into` use `_cvals_rows`; `vols_ids_into` uses
  `_cvals_ids`; `mesh.vols_grads` uses `_cgrads`; `min_vol` uses `_cmin_vol`; `regions(n, A,
  tv_m)` with 8 columns in `tv_m` uses `_uf_tv` (no (m, 8) table of local ids). With
  `COMPILED` false all of them are the NumPy reference of Task 4. For `Mesh3` and `Mesh2`
  nothing changes (dispatch on `isinstance(mesh, MeshCell)`).
- All compiled forms of a value give the same bits (rows, ids, gradients, the smallest).

- [ ] **Step 1: Write the failing tests**

```python
@compiled_only
@pytest.mark.parametrize('table', ['CELL_ALL', 'CELL_SIX'])
def test_the_compiled_cell_values_and_gradients_are_the_reference(monkeypatch, table):
    _u, U, mesh, ids, tv, kind = _cells(seed=11, sigma=0.25, table=getattr(fl, table))
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        tv0, kind0 = mesh.simplices(ids)
        v0, g0 = mesh.vols_grads(U, tv0, kind0)
        low0 = fl.min_vol(mesh, U)
    assert (tv.dtype, kind.dtype) == (tv0.dtype, kind0.dtype) == (np.int32, np.int8)
    assert (tv == tv0).all() and (kind == kind0).all()
    va, gr = mesh.vols_grads(U, tv, kind)
    assert np.abs(va - v0).max() < 1e-12 and np.abs(gr - g0).max() < 1e-12
    some = np.sort(np.random.default_rng(1).choice(ids.size, ids.size // 3, replace=False))
    v1 = fl.vols_into(mesh, U, tv, kind, np.empty(ids.size))
    v2 = fl.vols_into(mesh, U, tv, kind, np.full(ids.size, np.nan), rows=some)
    v3 = fl.vols_ids_into(mesh, U, ids, np.empty(ids.size))
    v4 = fl.vols_ids_into(mesh, U, some, np.full(ids.size, np.nan))
    assert (v1 == va).all() and (v1 == v3).all() and (v1 == mesh.vols(U, tv, kind)).all()
    assert (v2[some] == v1[some]).all() and (v4[some] == v1[some]).all()
    assert np.isnan(np.delete(v2, some)).all() and np.isnan(np.delete(v4, some)).all()
    assert fl.min_vol(mesh, U) == v1.min() and abs(low0 - v1.min()) < 1e-12


@compiled_only
def test_the_regions_of_cell_conditions_are_the_generic_ones(monkeypatch):
    _u, _U, mesh, ids, tv, _kind = _cells()
    rng = np.random.default_rng(2)
    A = np.sort(rng.choice(mesh.n, mesh.n // 5, replace=False))
    sub = np.sort(rng.choice(ids.size, ids.size // 6, replace=False))
    got = fl.regions(mesh.n, A, tv[sub])
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want = fl.regions(mesh.n, A, tv[sub])
    assert got[0] == want[0] > 1
    assert (got[1] == want[1]).all() and (got[2] == want[2]).all()
```

- [ ] **Step 2: Run them** - Expected: FAIL (the values differ in the last bits between forms,
  or `MeshCell` has no `T`).
- [ ] **Step 3: Port the kernels and wire the dispatch of the Interfaces.**
- [ ] **Step 4: Run NEW** - Expected: PASS (Task 4's tests too: they force the NumPy path).
- [ ] **Step 5: OLD, RUFF, ASCII, commit** (`FSP 3D, all tests: compiled values, gradients,
  vertex table and regions of the cell element`).

### Task 6: Compiled curvature and assembly

**Files:**
- Modify: `S/fsp_local.py`: the `if njit:` block; `assemble_slots`, `curvature`,
  `complete_near_wall`
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Consumes: `MeshCell` with `T`, `slot`, `slot_off`, `off`, `koff0`; `psd_hess` (Task 4).
- Produces, inside `if njit:`, under the names and argument lists of
  `tets_trial/cell_kernels.py`: `_add_mode`, `_member_psd`, `_kind_psd`, `_cassemble` (they
  use the solver's own `_eig3`).
- Changes: `assemble_slots(mesh, u, tv, kind, gr, w1, d2, F, rF)` for a `MeshCell`: the same
  return `(Hd, cols, g)` with 27 slots a vertex (`Hd` (F.size, 27, 3, 3), the diagonal block
  in slot 13), assembled by `_cassemble`; port of the wrapper of the same name there. For
  `Mesh3`: today's code, unchanged.
- Changes: `curvature(...)` for a `MeshCell` takes `mesh.psd_hess(u, tv, kind, w1)` restricted
  to `fi` and scatters it, with no eigen-decomposition of the whole Hessian (the member-wise
  sum is the term on both paths, section 4.3). For `Mesh3` and `Mesh2`: unchanged.
- Changes: `complete_near_wall` reads the number of vertex slots from `tv.shape[1]` in place
  of the literal 4 (the same result for 4).

- [ ] **Step 1: Write the failing tests**

```python
def _dense(Hd, cols):
    """The matrix that block slots hold, dense."""
    H = np.zeros((3 * Hd.shape[0], 3 * Hd.shape[0]))
    for r, s in np.argwhere(cols >= 0):
        H[3 * r : 3 * r + 3, 3 * cols[r, s] : 3 * cols[r, s] + 3] += Hd[r, s]
    return H


def _dense_reference(U, mesh, tv, kind, gr, w1, d2, F, rF):
    """I + the sum over simplices of (member-wise positive part of w1 * Hess + d2 * g g^T),
    and r + the sum of w1 * g, on the free vertices F, by dense algebra."""
    lf = np.full(mesh.n, -1)
    lf[F] = np.arange(F.size)
    H, g = np.eye(3 * F.size), rF.ravel().copy()
    P = _psd_reference(U, mesh, tv, kind, w1)
    for t in range(len(kind)):
        gt = gr[t].ravel()
        El = P[t] + d2[t] * np.outer(gt, gt)
        loc = lf[tv[t, 0] - mesh.koff0[kind[t]] + mesh.off]  # by corner: no id twice
        idx = (3 * loc[:, None] + np.arange(3)).ravel()
        ok = np.repeat(loc >= 0, 3)
        H[np.ix_(idx[ok], idx[ok])] += El[np.ix_(ok, ok)]
        g[idx[ok]] += w1[t] * gt[ok]
    return H, g


def _system(mesh, U, tv, kind, seed):
    """An active set, weights and free vertices for an assembly: tv, kind, gr, w1, d2, F, rF."""
    rng = np.random.default_rng(seed)
    act = np.sort(rng.choice(len(kind), len(kind) // 4, replace=False))
    _va, gr = mesh.vols_grads(U, tv[act], kind[act])
    w1 = -rng.uniform(0.1, 1.0, act.size)
    w1[::7] = 0.0  # simplices without a first weight
    d2 = rng.uniform(0.1, 1.0, act.size)
    F = np.sort(rng.choice(mesh.n, mesh.n // 2, replace=False))
    return tv[act], kind[act], gr, w1, d2, F, rng.normal(0, 1, (F.size, 3))


@compiled_only
def test_the_cell_assembly_is_dense_algebra():
    _u, U, mesh, _ids, tv, kind = _cells(seed=11, sigma=0.25)
    tva, ka, gra, w1, d2, F, rF = _system(mesh, U, tv, kind, 5)
    Hd, cols, g = fl.assemble_slots(mesh, U, tva, ka, gra, w1, d2, F, rF)
    Hr, gref = _dense_reference(U, mesh, tva, ka, gra, w1, d2, F, rF)
    Hc = _dense(Hd, cols)
    assert Hd.shape[1:] == (27, 3, 3)
    assert np.abs(Hc - Hr).max() < 1e-13 * max(1.0, np.abs(Hr).max())
    assert np.abs(g - gref).max() < 1e-13 * max(1.0, np.abs(gref).max())
    assert np.linalg.eigvalsh(Hc).min() > 0.99  # the identity plus positive semi-definite terms
    rr, ss = np.nonzero(cols >= 0)
    assert (F[cols[rr, ss]] - F[rr] == mesh.slot_off[ss]).all()


@compiled_only
def test_the_compiled_curvature_is_the_member_wise_positive_part():
    _u, U, mesh, ids, tv, kind = _cells(seed=11, sigma=0.25)
    rng = np.random.default_rng(6)
    rows = np.unique(np.concatenate([rng.choice(ids.size, 60, replace=False), np.arange(35)]))
    F, rF = np.arange(mesh.n), np.zeros((mesh.n, 3))
    for w in (-0.7, 0.4):
        for r in rows:  # one condition at a time: the matrix less the identity is its term
            one, w1 = slice(r, r + 1), np.array([w])
            Hd, cols, _g = fl.assemble_slots(
                mesh, U, tv[one], kind[one], np.zeros((1, 8, 3)), w1, np.zeros(1), F, rF
            )
            P = _dense(Hd, cols) - np.eye(3 * mesh.n)
            base = tv[r, 0] - mesh.koff0[kind[r]]
            idx = (3 * (base + mesh.off)[:, None] + np.arange(3)).ravel()
            want = _psd_reference(U, mesh, tv[one], kind[one], w1)[0]
            assert np.abs(P[np.ix_(idx, idx)] - want).max() < 1e-12
            P[np.ix_(idx, idx)] = 0.0
            assert not P.any()


@compiled_only
def test_the_six_as_cell_conditions_are_the_six_as_tetrahedra():
    shape = (4, 5, 6)
    U = sb.noise((3, *shape), 11, 0.25).reshape(3, -1).T.copy()
    m3, mc = fl.Mesh3(shape), fl.MeshCell(shape, fl.CELL_SIX)
    ids = np.arange(m3.n_simp)
    tv3, k3 = m3.simplices(ids)
    tvc, kc = mc.simplices(ids)
    assert mc.n_simp == m3.n_simp and (k3 == kc).all()
    assert all(set(a) == set(b) for a, b in zip(tv3.tolist(), tvc.tolist(), strict=True))
    v3, g3 = m3.vols_grads(U, tv3, k3)
    vc, gc = mc.vols_grads(U, tvc, kc)
    assert np.abs(v3 - vc).max() < 1e-12
    G3, Gc = np.zeros((ids.size, m3.n, 3)), np.zeros((ids.size, m3.n, 3))
    np.add.at(G3, (ids[:, None], tv3), g3)  # by vertex: the two meshes order their slots apart
    np.add.at(Gc, (ids[:, None], tvc), gc)
    assert np.abs(G3 - Gc).max() < 1e-12
    rng = np.random.default_rng(4)
    act = np.sort(rng.choice(ids.size, ids.size // 4, replace=False))
    w1 = -rng.uniform(0.1, 1.0, act.size)
    w1[::7] = 0.0
    d2 = rng.uniform(0.1, 1.0, act.size)
    F = np.sort(rng.choice(m3.n, m3.n // 2, replace=False))
    rF = rng.normal(0, 1, (F.size, 3))
    H3, c3, r3 = fl.assemble_slots(m3, U, tv3[act], k3[act], g3[act], w1, d2, F, rF)
    Hc, cc, rc = fl.assemble_slots(mc, U, tvc[act], kc[act], gc[act], w1, d2, F, rF)
    assert np.abs(_dense(H3, c3) - _dense(Hc, cc)).max() < 1e-12
    assert np.abs(r3 - rc).max() < 1e-12


def test_the_numpy_curvature_of_cell_conditions_is_the_member_wise_sum(monkeypatch):
    monkeypatch.setattr(fl, 'COMPILED', False)
    _u, U, mesh, ids, tv, kind = _cells(shape=(3, 4, 4))
    w1 = -np.random.default_rng(7).uniform(0.1, 1.0, ids.size)
    cm = (3 * tv[:, :, None] + np.arange(3)).reshape(ids.size, 24).astype(np.int64)
    P = fl.curvature(mesh, U, tv, kind, w1, cm, np.arange(24), 3 * mesh.n, chunk=50).toarray()
    R = _psd_reference(U, mesh, tv, kind, w1)
    want = np.zeros_like(P)
    for t in range(ids.size):
        idx = (3 * (tv[t, 0] - mesh.koff0[kind[t]] + mesh.off)[:, None] + np.arange(3)).ravel()
        want[np.ix_(idx, idx)] += R[t]
    assert np.abs(P - want).max() < 1e-12
```

- [ ] **Step 2: Run them** - Expected: FAIL (`assemble_slots` builds 12 x 12 blocks from 4
  slots; `curvature` takes the positive part of the whole Hessian).
- [ ] **Step 3: Port the kernels and make the three changes of the Interfaces.**
- [ ] **Step 4: Run NEW** - Expected: PASS.
- [ ] **Step 5: OLD, CROPS (`assemble_slots`, `curvature` and `complete_near_wall` serve the
  six too), RUFF, ASCII, commit** (`FSP 3D, all tests: compiled curvature and assembly of the
  cell element`).

### Task 7: The start and the step-length filter of the cell element

**Files:**
- Modify: `S/fsp_local.py`: the `if njit:` block; `inflate`
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Consumes: `MeshCell` with `T`; `min_vol`; `inflate(..., vol=None, ...)` (Task 3).
- Produces, inside `if njit:`, under the names and argument lists of
  `tets_trial/cell_kernels.py`: `_cinflate_loop(u, d, alpha, ut, ch, s_lim, tau, D, H, W, off,
  T)`, `_d3`, `_crefused(U0, U1, tv, kind, tlab, s_old, keep, kmax, out, off, koff0, T)`.
- Changes: `inflate` for a `MeshCell` on the compiled path with `vol=None` runs
  `_cinflate_loop` (no value per condition). A `MeshCell` with a `vol` array takes the loop of
  the NumPy branch on either path (it is generic over the mesh).

- [ ] **Step 1: Write the failing tests**

```python
@compiled_only
@pytest.mark.parametrize('sigma', [0.6, 2.5])
def test_the_compiled_cell_start_is_the_numpy_start(monkeypatch, sigma):
    phi = sb.noise((3, 6, 7, 8), 3, sigma)
    mesh = fl.MeshCell(phi.shape[1:])
    u_in = phi.reshape(3, mesh.n).T.copy()
    s_lim = 0.5 * mesh.s_hat

    def start(vol):
        u = np.zeros_like(u_in)
        return u, [fl.inflate(mesh, u, t, vol, s_lim) for t in (0.5 * u_in, u_in)]

    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want, passes = start(np.full(mesh.n_simp, mesh.rest))
    got, again = start(None)
    assert again == passes
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
    assert fl.min_vol(mesh, got) - fl.TAU >= s_lim - 1e-12  # no condition ends under the limit
    assert (got != 0).any() and (got != u_in).any()  # it moved, and it was held back


@compiled_only
@pytest.mark.parametrize('scale', [0.5, 30.0])  # an ordinary step, and one of tens of voxels
def test_the_cell_step_length_filter_lies_between_the_direct_bounds(scale):
    _u, U, mesh, ids, tv, kind = _cells(seed=11, sigma=0.25)
    rng = np.random.default_rng(8)
    U1 = U + rng.normal(0, scale, U.shape) * (rng.random((U.shape[0], 1)) < 0.6)
    v = fl.vols_into(mesh, U, tv, kind, np.empty(ids.size))
    ok = np.flatnonzero(v - fl.TAU > 0)
    s_old = (v - fl.TAU)[ok]
    out = np.zeros(ok.size, dtype=np.int64)  # every condition its own region
    fl._crefused(
        U, U1, tv[ok], kind[ok], np.arange(ok.size, dtype=np.int32), s_old,
        fl.KEEP, fl.SKIP_MAX, out, mesh.off, mesh.koff0, mesh.T,
    )  # fmt: skip
    clear, at_all = np.zeros_like(out), np.zeros_like(out)
    live_c, live_a = np.ones(ok.size, dtype=bool), np.ones(ok.size, dtype=bool)
    al = 1.0
    for _ in range(fl.SKIP_MAX):
        vt = fl.vols_into(mesh, U + al * (U1 - U), tv[ok], kind[ok], np.empty(ok.size))
        live_c &= vt - fl.TAU < fl.KEEP * s_old - 1e-5  # refused with room to spare
        live_a &= ~(vt - fl.TAU >= fl.KEEP * s_old)  # refused at all
        clear += live_c
        at_all += live_a
        al *= 0.5
    assert (out <= at_all).all()  # never passes over a length the direct evaluation accepts
    assert out.max() > 0
    if scale < 1:
        assert (out >= clear).all()  # and misses no clear refusal
```

- [ ] **Step 2: Run them** - Expected: FAIL (`vol=None` reaches the tetrahedron kernel with a
  `MeshCell`; `_crefused` missing).
- [ ] **Step 3: Port the three kernels and extend `inflate`.**
- [ ] **Step 4: Run NEW** - Expected: PASS.
- [ ] **Step 5: OLD, RUFF, ASCII, commit** (`FSP 3D, all tests: the start and the step-length
  filter of the cell element`).

### Task 8: `conditions=` on `fsp_local`

**Files:**
- Modify: `S/fsp_local.py`: `fsp_local` (signature, entry checks, the start block, the call of
  the step-length filter, its docstring); a new `_conditions_of` beside `_mg_of`
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Consumes: everything of Tasks 3 to 7.
- Produces: `_conditions_of(conditions, ndim, inplane, wide) -> bool` (True for `'all'`),
  raising `ValueError`:
  - another value: `conditions must be 'six' or 'all', not {conditions!r}`
  - `'all'` and `ndim != 4`: `conditions='all' is for 3D fields (2D has no such gap)`
  - `'all'` and `inplane`: `conditions='all' is not built for inplane=True`
  - `'all'` and `wide` above 0: `conditions='all' is not built for the wide form (wide > 0)`

  `wide` is the caller's argument as given: `None` (the default, 0 in 3D) is not a refusal.
- Produces: `fsp_local(..., near=None, conditions='six')`. `_conditions_of` is its FIRST
  check; under `'all'` the mesh is `MeshCell(phi.shape[1:])` (which refuses thin grids).
- Under `'all'`: with `init=`, the message of an uncertified start is `init= is not certified
  under conditions='all': smallest condition {v:+.5f}, wall {TAU}`; on the compiled path the
  start runs without values (`vol=None`) and, when levels follow, `vol` is filled once after
  it by `vols_ids_into` on chunks of 3,000,000 ids; the step-length filter is `_crefused`.
  Everything else in `fsp_local` is the code the six run.
- Under `'six'` nothing changes: same mesh, same start rule as Task 3, same kernels.

- [ ] **Step 1: Write the failing tests** (add `import json` to the imports of the file)

```python
ZERO = (
    'cd_nonpos', 'kuhn_nonpos', 'corner_cells', 'central_cells', 'ten_cells',
    'fold_corner', 'fold_inside', 'und',
)  # fmt: skip


def counts(field):
    """The eight counts of the code that shares nothing with the solver's kernels."""
    import other_measures as om
    import whole_cell as wc

    both = {**om.measure(field)[0], **wc.count(field)[0]}
    return {k: both[k] for k in ZERO}


def smallest(field):
    """The smallest of the 35 conditions over a (3, D, H, W) field."""
    U = np.ascontiguousarray(field.reshape(3, -1).T)
    return fl.min_vol(fl.MeshCell(field.shape[1:]), U)


def run_all(phi, **kw):
    """fsp_local under conditions='all': the output and the statistics of the last report."""
    last = {}
    out = fl.fsp_local(
        phi, conditions='all', log=None, on_level=lambda m, f, w, s: last.update(s), **kw
    )
    return out, last


def _border():
    f, r = np.zeros((3, 8, 9, 10)), sb.noise((3, 8, 9, 10), 17, 1.2)
    for ax in (1, 2, 3):  # folds in the first and last plane, row and column only
        for end in (0, -1):
            sl = [slice(None)] * 4
            sl[ax] = end
            f[tuple(sl)] = r[tuple(sl)]
    return f


ALL_CASES = {
    'noise': (lambda: sb.noise((3, 10, 12, 11), 1), {}),
    'other_size': (lambda: sb.noise((3, 7, 9, 13), 12), {}),
    'rough': (lambda: sb.noise((3, 8, 9, 10), 13, 1.5), {}),
    'dz0': (sb._dz0, {}),
    'border': (_border, {}),
    'one_layer': (lambda: sb.noise((3, 2, 9, 10), 14), {}),
    'multiscale': (lambda: sb.noise((3, 10, 12, 11), 3), {'start': 'multiscale'}),
    'multigrid': (lambda: sb.noise((3, 8, 10, 9), 15), {'small': 0, 'mg_min': 0}),
}


@compiled_only
@pytest.mark.parametrize('name', sorted(ALL_CASES))
def test_under_all_an_output_passes_every_test(name):
    make, kw = ALL_CASES[name]
    phi = make()
    out, last = run_all(phi, **kw)
    assert counts(out) == dict.fromkeys(ZERO, 0)
    assert smallest(out) > fl.TAU
    assert last['complete'] and last['smin'] > 0
    assert np.linalg.norm(out - phi) < np.linalg.norm(phi)  # nearer the input than the identity
    if name == 'multigrid':  # every part went to the multigrid, as the same switches do today
        assert last['mg'] > 0 and last['cg'] == 0


class Clock:
    """time.perf_counter replaced by a counter: one second per reading (as the tests of the
    budget in test_fsp_scripts.py)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


@compiled_only
def test_a_run_cut_by_its_budget_passes_every_test(monkeypatch):
    phi = sb.noise((3, 10, 12, 11), 16)
    monkeypatch.setattr(fl.time, 'perf_counter', Clock())
    out, last = run_all(phi, budget=6.5)
    assert last['complete'] is False and last['newton'] > 0  # cut inside the first level
    assert counts(out) == dict.fromkeys(ZERO, 0) and smallest(out) > fl.TAU


@compiled_only
def test_every_accepted_iterate_keeps_every_condition_above_the_wall():
    seen = []
    fl.fsp_local(
        sb.noise((3, 6, 8, 7), 21), conditions='all', log=None, snap_every=1,
        on_level=lambda m, f, w, s: seen.append(smallest(f)),
    )  # fmt: skip
    assert len(seen) > 10 and min(seen) > fl.TAU


@compiled_only
@pytest.mark.parametrize('seed', [31, 32])
def test_the_numpy_path_under_all_agrees_with_the_compiled_path(monkeypatch, seed):
    phi = sb.noise((3, 4, 6, 6), seed)
    got, _ = run_all(phi)
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want, _ = run_all(phi)
    for out in (got, want):
        assert counts(out) == dict.fromkeys(ZERO, 0)
    l2 = np.linalg.norm(want - phi)
    assert abs(np.linalg.norm(got - phi) - l2) <= 1e-3 * l2


@compiled_only
@pytest.mark.parametrize('seed', [1, 3])
def test_the_six_as_cell_conditions_solve_as_the_six_as_tetrahedra(monkeypatch, seed):
    phi = sb.noise((3, 10, 12, 11), seed)
    six = {}
    want = fl.fsp_local(phi, log=None, on_level=lambda m, f, w, s: six.update(s))
    monkeypatch.setattr(fl, 'CELL_ALL', fl.CELL_SIX)  # the cell path, on the six only
    got, cells = run_all(phi)
    assert abs(cells['newton'] - six['newton']) <= 2
    l2 = np.linalg.norm(want - phi)
    assert abs(np.linalg.norm(got - phi) - l2) <= 1e-4 * l2


def test_what_conditions_all_refuses():
    phi = sb.noise((3, 6, 7, 8), 1)
    flat = phi.copy()
    flat[0] = 0.0
    for kw, word in (({'inplane': True}, 'inplane'), ({'wide': 2.0}, 'wide')):
        with pytest.raises(ValueError, match=rf"conditions='all'.*{word}"):
            fl.fsp_local(flat, conditions='all', log=None, **kw)
    with pytest.raises(ValueError, match=r"conditions='all'.*3D"):
        fl.fsp_local(sb.noise((2, 9, 9), 1), conditions='all', log=None)
    with pytest.raises(ValueError, match="'six' or 'all'"):
        fl.fsp_local(phi, conditions='both', log=None)
    for shape in ((3, 6, 2, 8), (3, 6, 7, 2)):  # Review Focus 1
        with pytest.raises(ValueError, match=r"conditions='all'.*3 voxels"):
            fl.fsp_local(sb.noise(shape, 1), conditions='all', log=None)


@compiled_only
def test_a_field_that_passes_the_six_only_is_no_start_under_all():  # Review Focus 2
    phi = sb.noise((3, 8, 9, 10), 41)
    six = fl.fsp_local(phi, log=None)
    found = counts(six)
    assert found['kuhn_nonpos'] == 0 and any(found.values())  # the six pass, another test fails
    with pytest.raises(ValueError, match="not certified under conditions='all'"):
        fl.fsp_local(phi, conditions='all', init=six, mus=(0.05,), log=None)


@compiled_only
def test_a_field_that_already_passes_comes_back_as_it_went_in():  # Review Focus 5
    phi = sb.noise((3, 8, 9, 10), 51, 0.01)
    assert counts(phi) == dict.fromkeys(ZERO, 0)
    np.testing.assert_array_equal(fl.fsp_local(phi, conditions='all', log=None), phi)


@crops
@compiled_only
@pytest.mark.parametrize('name', sorted(sb.CROP_FILES))
def test_the_crops_under_all_pass_every_test_at_the_trial_distance(name):
    rec = TRIAL / 'runs_cells_v2' / f'{name}_ac35.json'
    if not rec.exists():
        pytest.skip(f'no record {rec}')
    phi = sb.crop(name)
    out = fl.fsp_local(phi, conditions='all', log=None)
    assert counts(out) == dict.fromkeys(ZERO, 0)
    want = json.loads(rec.read_text())['l2']
    assert abs(np.linalg.norm(out - phi) - want) <= 1e-3 * want
```

- [ ] **Step 2: Run them** - Expected: FAIL, `fsp_local() got an unexpected keyword argument
  'conditions'`.
- [ ] **Step 3: Implement the Interfaces above.** Add `conditions` to the docstring of
  `fsp_local`: what `'all'` enforces (the 35 conditions of section 4.1, one wall), what it
  refuses and why, and that an output then passes the six, the ten, the usual check and the
  whole-cell test.
- [ ] **Step 4: Run NEW** - Expected: PASS. A test of this step that fails for a reason other
  than a slip in the wiring (a count that is not 0, an iterate under the wall, a distance out
  of tolerance) is a finding about the method: report it as DONE_WITH_CONCERNS with the
  numbers; do not loosen the test.
- [ ] **Step 5: OLD, CROPS (28 passed: the six bit for bit, the 35 conditions at the trial's
  distance), RUFF, ASCII, commit** (`FSP 3D, all tests: conditions='all' on fsp_local`).

### Task 9: The slab driver, the command line, the record

**Files:**
- Modify: `S/fsp_local.py`: `fsp_slabs` (the entry checks, `start_kw`, its docstring),
  `SLAB_KW`, `OPTIONS`, `main`, the module docstring (usage line, exit statuses)
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Consumes: `fsp_local(..., conditions=)`, `_conditions_of`, `min_vol`, `MeshCell` (Tasks 3
  to 8); `other_measures.measure`, `whole_cell.count` (Task 2).
- `fsp_slabs`: `'conditions'` joins `SLAB_KW`; it is checked by `_conditions_of(..., 4, ...)`
  before the start ("refused here, not after the start", as `mg`), handed to the start
  (`start_kw`) and to every slab solve.
- Command line: `conditions=six|all` joins `OPTIONS` and the usage line. Right after the check
  that the field is 3D, `main` calls `_conditions_of` (with `inplane` and `wide` as the
  command line gives them, `None` for a `wide` that is not given) and, under `'all'`, builds
  `MeshCell(phi.shape[1:])`; a `ValueError` of either ends the run by `sys.exit(str(err))`,
  with or without `slab=`, before a record or a field is written.
  The value goes into `kw` (and so into the record's `opts`) only when it is `'all'`: a record
  without it is a run under the six, an explicit `conditions=six` records nothing, and the
  existing comparison of `opts` refuses a resume under the other value, also when only the
  start is saved. `head['settings']` is not touched.
- Produces: `TESTS_ZERO = ('cd_nonpos', 'kuhn_nonpos', 'corner_cells', 'central_cells',
  'ten_cells', 'fold_corner', 'fold_inside', 'und')`.
- Under `'all'` every level's record gains `min_cond`: the smallest of the 35 conditions over
  the reported field (`min_vol` of a `MeshCell` on the field as an (n, 3) C-contiguous array),
  computed right after the census and before anything is written, and printed at the end of
  the level's line as ` | all conditions min {v:+.5f}`. A level whose `min_cond` is below
  `THR` fails as a level with folds does today (the field goes to `TAG_FAILED.npy`,
  `AssertionError`).
- Under `'all'`, at the end of a run (slab driver or not; also a run cut by its budget and a
  resumed finished run), before `finish()`: the field is read as a memory map from the file
  that holds it (`where['field']`); `measure` and `count` run on it; the record gains
  `tests = {**tot, **{'min_' + k: v for k, v in mins.items()}, **n, 'min_bernstein': lo}`,
  written as a level's record is (temporary name, flushed, `_move`). All of `TESTS_ZERO` at
  0: one line on stdout,
  `{tag} passes the six, the ten, the usual check and the whole-cell test: smallest Jacobian
  {cd:+.4f} (central differences), {kuhn:+.5f} (the six), {corner:+.4f} (corners),
  {central:+.4f} (central pair), {lo:+.4f} (Bernstein coefficient)` (the four of `mins`, then
  `lo`; one line, single spaces); then `finish()`. Otherwise: one line on stderr,
  `{tag} does NOT pass every test: ` followed by `name=count` for every name of `TESTS_ZERO`
  whose count is not 0, separated by `, `; then `sys.exit(4)`; no file is removed.
- Under `'six'` the record, the printed lines, the number of record writes and the exit
  statuses are today's.
- Module docstring: exit status 4; the option in the usage line as `[conditions=six|all]`.

- [ ] **Step 1: Write the failing tests**

```python
def run_main(monkeypatch, folder, phi, *args):
    """fl.main() on phi in folder, slabs of 6, two levels: the exit status (0, a number, or
    the message of a refusal) and the record, if there is one."""
    folder.mkdir(exist_ok=True)
    np.save(folder / 'in.npy', phi)
    argv = ['fsp_local.py', str(folder / 'in.npy'), 'run', 'slab=6', 'mus=0.05,0.01']
    monkeypatch.setattr(sys, 'argv', [*argv, f'out={folder / "out"}', *args])
    status = 0
    try:
        fl.main()
    except SystemExit as stop:
        status = stop.code
    rec = folder / 'out' / 'run.json'
    return status, json.loads(rec.read_text()) if rec.exists() else None


class Stop(Exception):
    pass


def lost_run(monkeypatch, folder, phi, *args, after=0.05):
    """A command-line run in folder that ended, as a lost run does, once the report of level
    `after` was written."""
    real = fl.fsp_slabs

    def slabs(phi, slab, on_level=None, **kw):
        def report(m, f, w, s):
            on_level(m, f, w, s)
            if m == after:
                raise Stop

        return real(phi, slab, on_level=report, **kw)

    with monkeypatch.context() as m:
        m.setattr(fl, 'fsp_slabs', slabs)
        with pytest.raises(Stop):
            run_main(m, folder, phi, *args)


def held(name):
    """os.replace that refuses to move a file onto `name`, as the system does while another
    program holds that file open."""
    real = os.replace

    def replace(src, dst, *a, **k):
        if os.path.basename(os.fspath(dst)) == name:
            raise PermissionError(13, 'held (test)')
        return real(src, dst, *a, **k)

    return replace


@compiled_only
def test_a_slab_run_under_all_passes_every_test_whatever_the_workers():
    phi = sb.noise((3, 14, 9, 10), 7)
    two = fl.fsp_slabs(phi, 6, conditions='all', workers=2, log=None)
    assert counts(two) == dict.fromkeys(ZERO, 0) and smallest(two) > fl.TAU
    np.testing.assert_array_equal(fl.fsp_slabs(phi, 6, conditions='all', workers=3, log=None), two)
    one = fl.fsp_slabs(phi, 6, conditions='all', log=None)
    assert counts(one) == dict.fromkeys(ZERO, 0)
    with pytest.raises(ValueError, match=r"conditions='all'.*inplane"):
        fl.fsp_slabs(phi, 6, conditions='all', inplane=True, log=None)


@compiled_only
def test_the_command_line_under_all_counts_every_test(monkeypatch, tmp_path, capsys):
    phi = sb.noise((3, 14, 9, 10), 7)
    status, rec = run_main(monkeypatch, tmp_path / 'all', phi, 'conditions=all')
    assert status == 0 and fl.TESTS_ZERO == ZERO
    assert rec['opts'] == {'mus': [0.05, 0.01], 'slab': 6, 'conditions': 'all'}
    assert {k: rec['tests'][k] for k in ZERO} == dict.fromkeys(ZERO, 0)
    assert rec['tests']['min_bernstein'] > 6 * fl.THR
    assert [r['mu'] for r in rec['levels']] == ['inflate', 0.05, 0.01]
    assert all(r['min_cond'] > fl.TAU for r in rec['levels'])
    out = capsys.readouterr().out
    assert 'run passes the six, the ten, the usual check and the whole-cell test' in out
    assert out.count('| all conditions min +') == 3
    assert counts(np.load(tmp_path / 'all' / 'out' / 'run.npy')) == dict.fromkeys(ZERO, 0)
    # under the six the record is today's, with or without the option
    for folder, args in (('six', ()), ('six2', ('conditions=six',))):
        status, rec = run_main(monkeypatch, tmp_path / folder, phi, *args)
        assert status == 0 and rec['opts'] == {'mus': [0.05, 0.01], 'slab': 6}
        assert 'tests' not in rec and all('min_cond' not in r for r in rec['levels'])
    assert 'all conditions' not in capsys.readouterr().out
    status, rec = run_main(monkeypatch, tmp_path / 'bad', phi, 'conditions=all', 'inplane=1')
    assert "conditions='all'" in str(status) and rec is None


@compiled_only
def test_a_saved_run_is_not_continued_under_the_other_conditions(monkeypatch, tmp_path):
    phi = sb.noise((3, 14, 9, 10), 7)  # Review Focus 3
    lost_run(monkeypatch, tmp_path / 'six', phi)
    status, _ = run_main(monkeypatch, tmp_path / 'six', phi, 'resume=1', 'conditions=all')
    assert 'other options' in str(status)
    status, rec = run_main(monkeypatch, tmp_path / 'six', phi, 'resume=1', 'conditions=six')
    assert status == 0 and 'conditions' not in rec['opts']  # a record without it is the six
    lost_run(monkeypatch, tmp_path / 'start', phi, after='inflate')  # only the start is saved
    status, _ = run_main(monkeypatch, tmp_path / 'start', phi, 'resume=1', 'conditions=all')
    assert 'other options' in str(status)
    lost_run(monkeypatch, tmp_path / 'all', phi, 'conditions=all')
    status, _ = run_main(monkeypatch, tmp_path / 'all', phi, 'resume=1')
    assert 'other options' in str(status)
    status, rec = run_main(monkeypatch, tmp_path / 'all', phi, 'resume=1', 'conditions=all')
    assert status == 0 and {k: rec['tests'][k] for k in ZERO} == dict.fromkeys(ZERO, 0)
    run_main(monkeypatch, tmp_path / 'whole', phi, 'conditions=all')
    np.testing.assert_array_equal(
        np.load(tmp_path / 'all' / 'out' / 'run.npy'),
        np.load(tmp_path / 'whole' / 'out' / 'run.npy'),
    )
    again, rec2 = run_main(monkeypatch, tmp_path / 'all', phi, 'resume=1', 'conditions=all')
    assert again == 0 and rec2 == rec  # a finished run, counted again: the same record


@compiled_only
def test_a_failed_count_ends_the_run_with_status_4(monkeypatch, tmp_path, capsys):
    import other_measures as om

    phi = sb.noise((3, 14, 9, 10), 7)  # Review Focus 4
    monkeypatch.setattr(os, 'replace', held('run.npy'))
    status, rec = run_main(monkeypatch, tmp_path / 'held', phi, 'conditions=all')
    assert status == 3  # the counts pass; the result is whole in the saved file
    assert {k: rec['tests'][k] for k in ZERO} == dict.fromkeys(ZERO, 0)
    assert counts(np.load(tmp_path / 'held' / 'out' / rec['field'])) == dict.fromkeys(ZERO, 0)
    real = om.measure

    def two_voxels(f, layers=12):
        tot, mins = real(f, layers)
        return {**tot, 'cd_nonpos': 2}, mins

    monkeypatch.setattr(om, 'measure', two_voxels)
    capsys.readouterr()
    status, rec = run_main(monkeypatch, tmp_path / 'bad', phi, 'conditions=all')
    assert status == 4 and rec['tests']['cd_nonpos'] == 2  # a failed count wins over "held"
    assert 'run does NOT pass every test' in capsys.readouterr().err
    assert (tmp_path / 'bad' / 'out' / rec['field']).exists()
```

- [ ] **Step 2: Run them** - Expected: FAIL, `fsp_slabs() got an unexpected keyword argument
  'conditions'`.
- [ ] **Step 3: Implement the Interfaces above.** `main` imports `measure` and `count` where
  it needs them, as it imports `census` (so that a test can replace them).
- [ ] **Step 4: Run NEW** - Expected: PASS.
- [ ] **Step 5: OLD (the record tests of the six among them: exact `opts` and `settings`, the
  count of record writes, a held file), CROPS, RUFF, ASCII, commit** (`FSP 3D, all tests: the
  slab driver, the command line and the record under conditions='all'`).

### Task 10: The assembly kernel, one write per cell (taken only if it pays)

Section 4.6: symmetric updates, and one accumulation and one write into the matrix per cell in
place of one per condition. Same mathematics, different rounding. The task has two valid ends:
the kernel is changed, or it is left as it is and the report says why.

**Files:**
- Modify: `S/fsp_local.py`: `_cassemble` and the kernels it calls
- Test: `S/test_fsp_cells.py`

**Interfaces:**
- Consumes: `assemble_slots` for a `MeshCell` (Task 6). The rows of an active set are sorted
  by id (cell * nq + kind), so the conditions of one cell are neighbours in `tv` and `kind`.
- Produces: no change of any signature or of what `assemble_slots` returns.

- [ ] **Step 1: Pin today's results.** With the kernel untouched, print for every case of
  `ALL_CASES` the Newton count of the run and `np.linalg.norm(out - phi)`, and write them into
  a new test as literal numbers:

```python
PINNED = {}  # name -> (Newton steps, L2), measured before the assembly was changed


@compiled_only
@pytest.mark.parametrize('name', sorted(PINNED))
def test_the_assembly_gives_the_pinned_results(name):
    make, kw = ALL_CASES[name]
    phi = make()
    out, last = run_all(phi, **kw)
    newton, l2 = PINNED[name]
    assert abs(last['newton'] - newton) <= 2
    assert abs(np.linalg.norm(out - phi) - l2) <= 1e-4 * l2
```

  Run NEW: PASS (8 new cases). Commit (`FSP 3D, all tests: results pinned before the assembly
  changes`).
- [ ] **Step 2: Time the crops as they are.** With total CPU of the machine under 20 %, run
  `FSP_CROPS=1 $PY -m pytest "$S/test_fsp_cells.py" -q -k "crops and under_all" --durations=20
  -p no:cacheprovider` twice; note the sum of the 14 durations of each run and keep the lower.
- [ ] **Step 3: Change the kernel** as section 4.6 says.
- [ ] **Step 4: Run NEW** - Expected: PASS, in particular `test_the_cell_assembly_is_dense_algebra`
  (1e-13), `test_the_compiled_curvature_is_the_member_wise_positive_part`,
  `test_the_six_as_cell_conditions_are_the_six_as_tetrahedra` and the pinned results.
- [ ] **Step 5: Time the crops again** as in Step 2 and keep the lower of two runs.
- [ ] **Step 6: Decide.** Taken if every test passes and the 14 crops take at least 5 % less
  time than before. Otherwise restore `_cassemble` and its kernels to the commit of Step 1
  (the pinned test stays) and report the two times.
- [ ] **Step 7: OLD, CROPS, RUFF, ASCII, commit** (`FSP 3D, all tests: one write per cell in
  the assembly` or `... the assembly kernel stays: no gain on the crops`); the report gives
  the four timings.

---

## After the tasks (the controller's, not a task)

1. The whole-branch review, on the most capable model the user's rules allow for a subagent.
2. The acceptance nights of section 7, through the night queue, from a frozen copy of the
   built scripts (a run must not read a file that can change): run 0, raw B0039 under `'six'`
   against the stored field bit for bit; run 1, raw B0039 under `'all'`; run 2, the five other
   ordinary brains; run 3, B0304, only after the user is asked. Each reports the counts, the
   landmark residual, time, memory and the distance in three parts.
3. Two decisions for the user: whether `'all'` becomes the 3D default, and the branch.

## Self-review against the spec

| Spec | Where |
|---|---|
| 4.1 the 35 conditions, one wall | Task 4 (tables, asserts, the independent code), Task 8 |
| 4.2 the option, the refusals, the record | Task 8 (`_conditions_of`, thin grids), Task 9 |
| 4.3 `Mesh3` untouched, the cell mesh, kernels, the curvature as a member-wise sum | Tasks 4 to 7 |
| 4.4 a start that keeps nothing | Task 3 (the six), Task 7 (the cells), Task 8 (the rule) |
| 4.5 what a run reports | Task 2 (the scripts), Task 9 (`min_cond`, `tests`, status 4) |
| 4.6 the assembly kernel | Task 10 |
| 6 tests 1 to 8 | 1: Tasks 5, 6, 7; 2: Task 4; 3: Tasks 6, 8; 4: Tasks 8, 9; 5: Task 8; 6: Tasks 8, 9; 7: Tasks 1, 3; 8: Task 8 |
| 7 acceptance | "After the tasks" |

Points the plan settled beyond the first draft of the spec, all written into the spec on
2026-12-11: the start without values serves the six when the start runs alone (with levels in
the same call the six keep today's start, bit for bit by construction); a grid thinner than 3
voxels along y or x, and a field of 2^31 voxels or more, are refused under `'all'`;
`conditions` is recorded among a run's options only when it is `'all'`; a level whose smallest
condition is under the threshold fails as a level with folds does; the assembly kernel is
taken only for a gain of at least 5 % on the crops.

Checked before the build, on 2026-12-11, with the solver untouched (CODE 045f8c4d9c0d) and
the trial's kernels through a stand-in for the names this plan builds: the numbers of Task 2;
the start alone bit for bit on both paths, for both starts (Task 3); the test code of Tasks 4
and 6 as written here (the 35 conditions against the independent code, the assembly against
dense algebra, the member-wise curvature, the six as cells against the six as tetrahedra);
the claims of the start and filter tests of Task 7 and of the regions test of Task 5; every
case of `ALL_CASES`, the budget cut and the field that already passes (Task 8); Newton counts
and distances of the six as cells against the six (the same counts, 1e-8 relative). So a test
of these that fails during the build is first a finding about the port, not about the test.
Not run before the build: the NumPy path under `'all'` end to end, the slab driver and the
command line under `'all'` (Task 9), and Task 5's comparison of the two paths.
