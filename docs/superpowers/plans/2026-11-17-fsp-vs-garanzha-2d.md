# FSP against Garanzha's foldover-free maps (2D) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the feasible-side projection (FSP) and the method of Garanzha et al. (SIGGRAPH 2021, "Foldover-free maps in 50 lines of code") on the same 2D fields, with the same certificate, and report certification, closeness to the input, distortion and cost side by side.

**Architecture:** Three research scripts beside the existing FSP scripts, none of them in the package. `fsp_local.py` gets a 2D mesh, so the one algorithm runs on `(2, H, W)` fields as well as volumes. `garanzha2d.py` holds a vectorized transcription of the paper's Python listing plus a harness that runs the published listing itself, byte for byte, on a grid of ours, which is how the transcription is checked. `compare_garanzha_2d.py` picks the test fields by a fixed rule, runs one method at a time, scores every output with the canonical 2D metric block and writes the table.

**Tech Stack:** numpy / scipy; `benchmarks/canonical_2d.py` (case list, loader, metric block); the dvfopt constraint kernels; `ssloy/invertible-maps` `python/untangle.py` at commit `b3f2048f63a37b6853ae15b8fb677c122696480c`; pytest.

**Spec:** `docs/superpowers/notes/2026-09-11-untangling-comparison-handoff.md` section 2 (the pre-registered protocol), narrowed on 2026-11-17 by the user to "just compare with 2d garanzha", and re-pointed at FSP by `docs/superpowers/notes/2026-11-17-3d-review-feasible-side-projection.md` section 7a, test T2. Every difference from the handoff is listed under "Amendments" and is part of what the user approves.

## What this comparison can and cannot show

It shows how the two formulations behave on our kind of data in 2D: whether each certifies, how far each moves the field, and what each costs. It does not measure the 3D FSP code against the authors' 3D program; that needs their C++ build (see "Deferred" at the end).

Two facts found while planning shape everything below:

1. **The paper's 2D Python listing is a fixed demo.** `python/untangle.py` (40 lines) builds an 8x8 test grid in code, has no file input, and loops over quads and corners in the interpreter (about 0.1 ms per quad corner per energy evaluation, by estimate). It is usable as published only on grids of a few hundred vertices. So the table rows come from a vectorized transcription of the same 40 lines, and the published file is run only to prove the transcription equal to it on small grids.
2. **Garanzha's method keeps the outer ring where the input has it.** On a field whose border is folded there is nothing it can return. The three hard B0039 crops have such borders, and padding them with a collar that tapers to the identity adds more folds than the crops contain (z0_sliver: 18 folds, 737 added by a 12-pixel collar; measured 2026-11-17). So the test fields are the canonical 2D cases whose border is already fold-free: twelve of the forty folded small cases.

## Global Constraints

- **Where the code lives:** `docs/superpowers/notes/feasible-side-scripts/`. Nothing under `dvfopt/`, `benchmarks/` or `tests/` changes. Outputs go to `benchmarks/output/feasible_side_2d/` (gitignored).
- **Commits:** none unless the user asks. The FSP note and scripts are untracked today; each task ends with a ledger entry instead (`.superpowers/sdd/2026-11-17-fsp-vs-garanzha-2d/progress.md`).
- **Do not edit `fsp_local.py` while a launcher can still start a run from it.** Two chains started on 2026-11-17 (`run_t1.sh`, `run_t3.sh`) start later stages from the file on disk. Before Task 1, list the running processes: editing is safe once neither launcher is running, or each has started its last stage (`b0039_raw` for T1, `elastix_0.03` for T3).
- **Reference code is never edited.** `python/untangle.py` at the pinned commit, sha256 recorded in the ledger, kept under `benchmarks/output/untangler_ref/invertible-maps/` (gitignored), loaded by path only. Executing it needs the user's go-ahead: a trial run during planning was stopped by the permission classifier. Only Task 2's parity test executes it.
- **FSP settings are frozen at the end of Task 1:** `mus=(0.05, 0.01, 0.002, 0.0004)`, barrier support `s_hat` = 0.3 in determinant units (0.05 on tet volumes, 0.15 on triangle areas), `cg_max=200`, free boundary. They may be adjusted only on the synthetic fields of the test file, never on a comparison case; a later change is a logged amendment and the affected rows are re-run.
- **Certificate:** the bilinear one, four corner triangles per cell, as `canonical_2d.metrics` computes it. Every output is scored at 0 (`bilinear_n_neg_final == 0`) and at 0.01 (`bilinear_n_below_final == 0`, the benchmark's `certified`).
- **Timing:** one run at a time on an otherwise idle box (check the process list first; the 2026-11-17 chains must be finished), with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to `1`.
- **Wall cap:** 3600 s per run for every method. A capped Garanzha run reports the last outer iteration it completed.
- **Code and comments are plain ASCII**; `ruff check` and `ruff format --check` pass on the scripts folder.
- **Subagents:** sonnet by default, never fable (user rule). They work in the main checkout, one at a time; long runs are the controller's.

### Amendments to the handoff's protocol (pre-registered here)

1. **Method under test is FSP**; the windowed engine appears as one comparison row at its package default.
2. **2D only, Garanzha only.** TLC and the 3D programs are out of scope.
3. **Test fields are chosen by rule, not by name:** every case of the canonical benchmark's small sources (`origins`, `synthetic`, `crops`) that has at least one cell below 0.01 and no such cell on its outer cell ring. The handoff's fixed-ring rule cannot be met on the other cases.
4. **The reference row is a transcription**, labelled as such, with its equality to the published listing shown on small grids. The handoff asked for the code "as released"; the released 2D code cannot read a field or finish on one.
5. **The boundary is not forced.** Garanzha's method locks the outer ring by design. FSP and the engine leave it free; each row reports `ring_max_move`, and a row where it is not zero is marked as having solved a different boundary problem.
6. **Wall cap is 3600 s flat**, not four times the engine's wall.
7. **Distortion is reported as the listing's own objective** (mean of `trace(J^T J) / det J` over corner Jacobians; 2.0 for a conformal map), not the symmetric Dirichlet energy.

### Test fields expected under rule 3 (census of 2026-11-17)

| Case | Shape | Cells below 0.01 | Origin |
|---|---|---|---|
| m1_laplacian_cohort_B0039_z264 | 320x456 | 1244 | real brain slice, Laplacian |
| m1_laplacian_synthetic_clean | 192x192 | 5 | Laplacian, synthetic landmarks |
| m1_laplacian_synthetic_collapse | 192x192 | 87 | same, collapsed landmarks |
| m1_laplacian_synthetic_mixed | 192x192 | 385 | same, mixed defects |
| m3_transmorph_cohort_diffeo | 96x128 | 17 | TransMorph, diffeomorphic head |
| m3_transmorph_ellipses_direct | 64x64 | 741 | TransMorph, direct head |
| m3_voxelmorph_cohort_diffeo | 96x128 | 24 | VoxelMorph, diffeomorphic head |
| m3_voxelmorph_cohort_direct | 96x128 | 277 | VoxelMorph, direct head |
| m4_svf_synthetic_decimated | 128x128 | 75 | integrated velocity field |
| 01a_10x10_crossing | 10x10 | 16 | synthetic |
| bowtie_7x7_shoelace | 7x7 | 2 | synthetic |
| z0_sliver | 53x52 | 18 | hard B0039 crop |

Task 3 recomputes the list from the rule; if it differs from this table, the ledger records both and the rule wins.

## Review Focus

- **The refactor changing 3D results.** Expected: on a seeded noise volume and on `data/dvfs/crops_3d/sub20.npy`, `fsp_local` returns bit for bit what the unedited script returned just before the edit (Task 1). The outputs stored under `benchmarks/output/feasible_side_retime/` are not the reference: they predate the script's memory rewrite and agree with it to three digits only.
- **A wrong corner order or sign in the 2D mesh.** Expected: the mesh's triangle areas equal `SimplexConstraint2DBilinear.values` entry for entry, in the stated block order (Task 1).
- **The transcription drifting from the listing** (locked ring, the `eps` rule, coordinate units, ten outer iterations). Expected: energy and gradient equal the published file's to round-off at random states (Task 2).
- **A capped run.** Expected: the last completed outer iterate comes back with `hit_cap`, and the table still builds (Tasks 2 and 3).
- **A method that moves the border.** Expected: `ring_max_move` is reported for every row and is exactly 0 for the Garanzha rows (Tasks 2 and 3).

---

### Task 1: FSP on 2D fields

**Files:**
- Modify: `docs/superpowers/notes/feasible-side-scripts/fsp_local.py`
- Create: `docs/superpowers/notes/feasible-side-scripts/test_fsp_scripts.py`

**Interfaces:**
- Produces, in `fsp_local.py`:
  - `Mesh3(shape)`: today's `Mesh`, renamed; `(D, H, W)`, six Kuhn tets per cell. Class attributes `dim = 3`, `nv = 4`, `rest = 1 / 6`, `s_hat = 0.05`, `pairs` = the six vertex pairs.
  - `Mesh2(shape)`: `(H, W)`, four corner triangles per cell. `dim = 2`, `nv = 3`, `rest = 0.5`, `s_hat = 0.15`, `pairs = [(0, 1), (0, 2), (1, 2)]`. Vertex id `y*W + x`; cell id `cy*(W-1) + cx`; simplex id `cell*4 + kind`; kind = the cell corner the triangle sits at, `2*iy + ix` (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right, y = row). Triangle of corner `c` = (`c`, its x-neighbour, its y-neighbour); signed area = `sign * 0.5 * (ex_x*ey_y - ex_y*ey_x)` with `ex`, `ey` the edges to those neighbours and `sign = +1` for corners 0 and 3, `-1` for 1 and 2.
  - Both classes: attributes `shape`, `n` (vertices), `n_simp`; methods `simplices(ids) -> (verts (m, nv), kind (m,))`, `touching(verts) -> sorted simplex ids of the cells with a corner in verts`, `chunks(verts, size=3_000_000)`, `vols(U, tv, kind) -> (m,)`, `vols_grads(U, tv, kind) -> ((m,), (m, nv, dim))`. `U` is `(n, dim)` displacement in `(z, y, x)` or `(y, x)` component order.
  - `fsp_local(phi, mus=(0.05, 0.01, 0.002, 0.0004), s_hat=None, max_newton=60, tol=1e-5, cg_max=200, rtol=1e-4, small=1500, inplane=False, budget=None, snap_every=0, on_level=None, log=print) -> np.ndarray`: accepts `(3, D, H, W)` and `(2, H, W)`, returns the same shape. `s_hat=None` means the mesh's own. `inplane=True` on a 2D field raises `ValueError`.
  - The command line stays 3D only and says so on a 2D file.

- [ ] **Step 1: Confirm the file may be edited** (the launcher rule in Global Constraints) and save the regression references from the unedited script:

```bash
mkdir -p benchmarks/output/feasible_side_2d
.venv/Scripts/python.exe -c "
import sys; sys.path.insert(0, 'docs/superpowers/notes/feasible-side-scripts')
import numpy as np, fsp_local as fl
out = 'benchmarks/output/feasible_side_2d/'
phi = np.random.default_rng(7).normal(0, 0.6, (3, 8, 9, 10))  # 467 of 504 cells folded
a, b = fl.fsp_local(phi, log=None), fl.fsp_local(phi, log=None)
print('repeatable:', np.array_equal(a, b)); np.save(out + 'baseline3d.npy', a)
np.save(out + 'baseline_sub20.npy', fl.fsp_local(np.load('data/dvfs/crops_3d/sub20.npy').astype(np.float64), log=None))"
```

Expected: `repeatable: True`. If it prints `False`, the two regression tests below compare with `np.testing.assert_allclose(..., rtol=1e-9, atol=1e-12)` instead of bit equality, and the ledger says so.

- [ ] **Step 2: Write the failing tests**

```python
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import fsp_local as fl  # noqa: E402

from dvfopt.constraints import SimplexConstraint2DBilinear  # noqa: E402
from dvfopt.core.windowed import min_field  # noqa: E402

OUT = Path('benchmarks/output/feasible_side_2d')


def bump(n=40, amp=1.6, sig=3.0):
    """(2, n, n) [dy, dx]: a radial pull toward the centre. bump() has 32 cells below 0.01,
    all within 3.2 px of the centre."""
    y, x = np.mgrid[0:n, 0:n].astype(float)
    c = (n - 1) / 2
    g = amp * np.exp(-((y - c) ** 2 + (x - c) ** 2) / (2 * sig**2))
    return np.stack([-g * (y - c), -g * (x - c)])


def cell_min(phi2):
    con = SimplexConstraint2DBilinear(shape=phi2.shape[1:])
    return min_field(con, np.ascontiguousarray(phi2))[:-1, :-1]


def test_mesh2_rest_triangles_are_exactly_half():
    m = fl.Mesh2((5, 6))
    tv, kind = m.simplices(np.arange(m.n_simp))
    assert m.n_simp == 4 * 4 * 5
    np.testing.assert_array_equal(m.vols(np.zeros((m.n, 2)), tv, kind), 0.5)


def test_mesh2_equals_the_bilinear_kernel():
    phi = np.random.default_rng(0).normal(0, 0.6, (2, 6, 7))
    m = fl.Mesh2((6, 7))
    ours = m.vols(phi.reshape(2, -1).T, *m.simplices(np.arange(m.n_simp))).reshape(-1, 4)
    con = SimplexConstraint2DBilinear(shape=(6, 7))
    repo = con.values(con.flatten(phi)).reshape(4, -1)  # blocks [T1, T2, U1, U2]
    np.testing.assert_allclose(ours, repo[[1, 3, 2, 0]].T, rtol=0, atol=1e-12)


@pytest.mark.parametrize('mesh', [fl.Mesh2((4, 5)), fl.Mesh3((3, 4, 5))])
def test_volume_gradients_match_finite_differences(mesh):
    rng = np.random.default_rng(1)
    U = rng.normal(0, 0.3, (mesh.n, mesh.dim))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    v, g = mesh.vols_grads(U, tv, kind)
    np.testing.assert_allclose(v, mesh.vols(U, tv, kind), rtol=0, atol=1e-14)
    for t in rng.integers(0, mesh.n_simp, 20):
        for a in range(mesh.nv):
            for c in range(mesh.dim):
                Up, Um = U.copy(), U.copy()
                Up[tv[t, a], c] += 1e-6
                Um[tv[t, a], c] -= 1e-6
                fd = (mesh.vols(Up, tv[t : t + 1], kind[t : t + 1]) - mesh.vols(Um, tv[t : t + 1], kind[t : t + 1]))[0] / 2e-6
                assert abs(fd - g[t, a, c]) < 1e-8


def test_touching_lists_every_simplex_of_the_cells_around_a_vertex():
    m = fl.Mesh2((5, 6))
    v = 2 * 6 + 3  # an interior vertex: four cells, sixteen triangles
    tv, _ = m.simplices(np.arange(m.n_simp))
    cells = np.unique(np.flatnonzero((tv == v).any(1)) // 4)
    np.testing.assert_array_equal(m.touching(np.array([v])), (cells[:, None] * 4 + np.arange(4)).ravel())


def test_fsp_2d_certifies_and_leaves_clean_cells_alone():
    phi = bump()
    assert (cell_min(phi) < 0.01).sum() == 32
    out = fl.fsp_local(phi, log=None)
    assert out.shape == phi.shape and cell_min(out).min() >= 0.01
    y, x = np.mgrid[0:40, 0:40]
    far = np.hypot(y - 19.5, x - 19.5) > 15
    # a vertex within 1e-13 px of its input is not moved at all (the script's cutoff), so the
    # bump's far tail (below 5e-14 px) stays at exactly 0: equal to the input to that tolerance
    np.testing.assert_allclose(out[:, far], phi[:, far], rtol=0, atol=1e-13)
    assert 0 < np.linalg.norm(out - phi) < np.linalg.norm(phi)


def test_fsp_returns_a_fold_free_field_unchanged():
    phi = 0.05 * np.random.default_rng(2).normal(size=(2, 20, 20))
    np.testing.assert_array_equal(fl.fsp_local(phi, log=None), phi)


def test_inplane_is_refused_in_2d():
    with pytest.raises(ValueError):
        fl.fsp_local(bump(12, sig=1.5), inplane=True, log=None)


def test_3d_output_is_unchanged_by_the_refactor():
    phi = np.random.default_rng(7).normal(0, 0.6, (3, 8, 9, 10))
    np.testing.assert_array_equal(fl.fsp_local(phi, log=None), np.load(OUT / 'baseline3d.npy'))


@pytest.mark.skipif(not (OUT / 'baseline_sub20.npy').exists(), reason='needs the gitignored crops')
def test_3d_crop_output_is_unchanged_by_the_refactor():
    out = fl.fsp_local(np.load('data/dvfs/crops_3d/sub20.npy').astype(np.float64), log=None)
    np.testing.assert_array_equal(out, np.load(OUT / 'baseline_sub20.npy'))
```

- [ ] **Step 3: Run them and see them fail**

Run: `.venv/Scripts/python.exe -m pytest docs/superpowers/notes/feasible-side-scripts/test_fsp_scripts.py -q`
Expected: errors on `fl.Mesh2` / `fl.Mesh3` (`AttributeError`).

- [ ] **Step 4: Implement.** Rename `Mesh` to `Mesh3` and move `edges`, `vols`, `vols_grads` into it as methods; add `Mesh2`; in `inflate` and `fsp_local` replace every tet-specific literal by the mesh's attribute (`4` by `mesh.nv`, `3` by `mesh.dim`, `1 / 6` by `mesh.rest`, `PAIRS` by `mesh.pairs`, the `0.05` default by `mesh.s_hat`). The arithmetic of the 3D path must stay operation for operation what it is today: the two regression tests compare bits.

- [ ] **Step 5: Run the tests and see them pass**

Run: the command of Step 3.
Expected: `10 passed` (9 if the crops are absent, with 1 skipped).

- [ ] **Step 6: Lint and record**

Run: `ruff check docs/superpowers/notes/feasible-side-scripts && ruff format --check docs/superpowers/notes/feasible-side-scripts`
Then write to the ledger: the test summary line, and for `bump()` the L2 move, the count of vertices that moved, and the wall of one run. These are the frozen FSP settings' first 2D numbers.

### Task 2: The Garanzha listing, transcribed and checked

**Files:**
- Create: `docs/superpowers/notes/feasible-side-scripts/garanzha2d.py`
- Create: `docs/superpowers/notes/feasible-side-scripts/test_garanzha2d.py`
- Fetch (gitignored): `benchmarks/output/untangler_ref/invertible-maps/`

**Interfaces:**
- Produces, in `garanzha2d.py`:
  - `pack(phi2, units='listing') -> (U, s)`: the listing's layout, `U = [x..., y...]` with vertex id `x + y*W`, positions (grid + displacement) divided by `s`; `s = max(H, W)` for `'listing'` (the listing's own grid has coordinates `index / n`), `s = 1.0` for `'index'`.
  - `unpack(U, shape, s) -> phi2`: the inverse, `(2, H, W)` `[dy, dx]`.
  - `min_det(U, shape) -> float`: the smallest corner determinant.
  - `energy(U, shape, eps, locked=True) -> (F, G)`: the listing's energy and gradient over all quad corners, with no Python loop over quads; `locked=True` zeroes the gradient on the outer ring, as the listing does.
  - `untangle_vec(phi2, units='listing', cap_s=None) -> (phi_out, rec)`: the listing's loop unchanged in substance: ten outer iterations; each computes `mindet`, sets `eps = sqrt(1e-6**2 + 0.04 * min(mindet, 0)**2)` and calls `scipy.optimize.fmin_l_bfgs_b(energy, x, factr=1e12)`. `rec` keys: `funcalls` (list, one per outer), `outers_done`, `mindet`, `own_success` (`mindet > 0`), `hit_cap`, `wall_s`. Past `cap_s` it stops and returns the result of the last completed outer (the input if none completed).
  - `run_listing(phi2, ref_path) -> (phi_out, ns)`: executes the published file's source, unmodified (`exec(compile(text, ref_path, 'exec'), ns)` in a fresh dict), after registering a stand-in `mesh` module in `sys.modules` whose `Mesh(...)` returns our grid (`nverts`, `quads` as `[v, v+1, v+1+W, v+W]`, `boundary` = outer ring, `x` from `pack(phi2, 'listing')`, `__str__` returning `''`, `show()` doing nothing); the previous `sys.modules['mesh']` entry is restored afterwards. `ns` is the listing's namespace: `ns['energy']`, `ns['eps']`, `ns['mesh'].x`.

- [ ] **Step 1: Fetch the reference at the pinned commit and record it**

```bash
mkdir -p benchmarks/output/untangler_ref && cd benchmarks/output/untangler_ref
git clone https://github.com/ssloy/invertible-maps
git -C invertible-maps checkout b3f2048f63a37b6853ae15b8fb677c122696480c
sha256sum invertible-maps/python/untangle.py
```

Write the hash to the ledger. Read the 40 lines before transcribing them.

- [ ] **Step 2: Write the failing tests**

```python
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import garanzha2d as g2  # noqa: E402
from test_fsp_scripts import bump  # noqa: E402

REF = Path('benchmarks/output/untangler_ref/invertible-maps/python/untangle.py')


def ringzero(phi):
    out = phi.copy()
    out[:, 0] = out[:, -1] = 0
    out[:, :, 0] = out[:, :, -1] = 0
    return out


def ring_ids(shape):
    r = np.ones(shape, dtype=bool)
    r[1:-1, 1:-1] = False
    return np.flatnonzero(r)


@pytest.mark.parametrize('units', ['listing', 'index'])
def test_pack_round_trip(units):
    phi = np.random.default_rng(0).normal(0, 0.6, (2, 6, 7))
    U, s = g2.pack(phi, units)
    np.testing.assert_allclose(g2.unpack(U, (6, 7), s), phi, rtol=0, atol=1e-12)


def test_identity_costs_two_per_corner_and_is_stationary():
    U, _ = g2.pack(np.zeros((2, 6, 7)))
    F, G = g2.energy(U, (6, 7), eps=0.0)
    assert F == pytest.approx(2.0 * 4 * 5 * 6, rel=1e-12) and np.abs(G).max() < 1e-9


def test_gradient_matches_finite_differences_and_the_ring_is_locked():
    phi = ringzero(bump(12, sig=1.5))  # 4 cells below 0.01
    U, _ = g2.pack(phi, 'index')  # unit cells, so every scale in this test is of order 1
    F, G = g2.energy(U, (12, 12), eps=0.1)
    ring = ring_ids((12, 12))
    assert not G[ring].any() and not G[ring + 144].any()
    free = np.setdiff1d(np.arange(288), np.concatenate([ring, ring + 144]))
    for i in np.random.default_rng(1).choice(free, 20, replace=False):
        Up, Um = U.copy(), U.copy()
        Up[i] += 1e-6
        Um[i] -= 1e-6
        fd = (g2.energy(Up, (12, 12), 0.1)[0] - g2.energy(Um, (12, 12), 0.1)[0]) / 2e-6
        assert abs(fd - G[i]) <= 1e-5 * max(1.0, abs(G[i]))


def test_untangle_keeps_the_ring_and_reports_success():
    phi = ringzero(bump(16, sig=2.0))  # 20 cells below 0.01
    out, rec = g2.untangle_vec(phi)
    ring = ring_ids((16, 16))
    np.testing.assert_allclose(out.reshape(2, -1)[:, ring], 0.0, rtol=0, atol=1e-12)
    assert rec['outers_done'] == 10 and not rec['hit_cap'] and rec['own_success'] == (rec['mindet'] > 0)


def test_a_capped_run_returns_what_it_has():
    phi = ringzero(bump(16, sig=2.0))
    out, rec = g2.untangle_vec(phi, cap_s=0.0)
    assert rec['hit_cap'] and rec['outers_done'] == 0
    np.testing.assert_array_equal(out, phi)


@pytest.mark.skipif(not REF.exists(), reason='needs the reference listing')
def test_the_transcription_equals_the_published_listing():
    phi = ringzero(bump(8, sig=1.0))  # 4 cells below 0.01, 49 quads: seconds in the interpreter
    out_ref, ns = g2.run_listing(phi, REF)
    rng = np.random.default_rng(3)
    for _ in range(5):
        U = ns['mesh'].x + 1e-3 * rng.normal(size=128)
        F_ref, G_ref = ns['energy'](U)
        F, G = g2.energy(U, (8, 8), ns['eps'])
        assert F == pytest.approx(F_ref, rel=1e-10)
        np.testing.assert_allclose(G, G_ref, rtol=0, atol=1e-8 * np.abs(G_ref).max())
    out, rec = g2.untangle_vec(phi)
    assert rec['own_success'] == (g2.min_det(g2.pack(out_ref)[0], (8, 8)) > 0)
    print('max |transcription - listing| in px:', np.abs(out - out_ref).max())
```

- [ ] **Step 3: Run and see them fail** with `No module named 'garanzha2d'`.

- [ ] **Step 4: Implement the six functions.** The listing's math, for reference while transcribing: per quad corner `J = [[x0, x1, x2, x3], [y0, y1, y2, y3]] @ Q[qc]`, `chi = det/2 + sqrt(eps^2 + det^2)/2`, `f = trace(J^T J) / chi`, summed over all corners; the gradient is skipped for boundary vertices.

- [ ] **Step 5: Run and see them pass.** The parity test executes the downloaded file. If the permission classifier stops it, do not route around it: stop, report, and ask the user to allow that one command or to run it and paste the summary line.

Run: `.venv/Scripts/python.exe -m pytest docs/superpowers/notes/feasible-side-scripts/test_garanzha2d.py -q -s`
Expected: `7 passed`, and one printed line with the largest difference between the two results. Copy that line and the pass summary to the ledger. A parity failure blocks Task 4: without it the Garanzha rows have no standing.

- [ ] **Step 6: Lint** as in Task 1.

### Task 3: Cases, runners, scores, table

**Files:**
- Create: `docs/superpowers/notes/feasible-side-scripts/compare_garanzha_2d.py`
- Create: `docs/superpowers/notes/feasible-side-scripts/test_compare_garanzha_2d.py`

**Interfaces:**
- Consumes: `fsp_local.fsp_local` (Task 1); `garanzha2d.untangle_vec`, `garanzha2d.energy`, `garanzha2d.pack`, `garanzha2d.min_det` (Task 2); from `benchmarks/canonical_2d.py` (import with `benchmarks/` on `sys.path`): `cases(source) -> list[Case]` (`.id`), `load_case(case) -> (3, 1, H, W)`, `as_field(arr)`, `metrics(phi_in, phi_out) -> dict`, `THRESHOLD`, `ERR_TOL`; `dvfopt.correct_dvf`.
- Produces:
  - `CAP_S = 3600`, `METHODS = ('fsp', 'engine', 'garanzha', 'garanzha_unit')`.
  - `eligible(phi2) -> bool`: some cell's bilinear minimum is below `THRESHOLD - ERR_TOL`, and none on the outer cell ring is.
  - `select() -> list[str]`: the ids of the eligible cases of `origins`, `synthetic`, `crops`, in that order.
  - `extras(phi_in2, phi_out2) -> dict`: `ring_max_move`; `rel_move` = L2 move divided by the L2 norm of the input after subtracting each channel's mean; `new_folds` = cells at or above 0.01 in the input and below it in the output; `distortion_mean` = `garanzha2d.energy(U, shape, eps=0.0, locked=False)[0]` per corner, `inf` when `min_det <= 0`.
  - `run(method, case_id) -> dict`: one record = `canonical_2d.metrics` block + `extras` + `wall_s`, `hit_cap`, `own_success`, and the method's own counters; written to `<out>/runs/<case_id>__<method>.json`, the output field beside it as `.npy`. `fsp` = `fsp_local(phi2, budget=CAP_S, log=None)`. `engine` = `correct_dvf(phi, constraint='bilinear', strategy='isqp_windowed', objective='l2', time_budget_s=CAP_S).corrected`. `garanzha` = `untangle_vec(phi2, 'listing', CAP_S)`. `garanzha_unit` = `untangle_vec(phi2, 'index', CAP_S)`. For `fsp` and `engine`, `hit_cap` is `wall_s >= CAP_S` and `own_success` is the certificate at 0.01.
  - `table_markdown(records) -> str`.
  - CLI: `--select`, `--run METHOD CASE`, `--table`.

- [ ] **Step 1: Write the failing tests**

```python
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import compare_garanzha_2d as cg  # noqa: E402
from test_fsp_scripts import bump  # noqa: E402
from test_garanzha2d import ringzero  # noqa: E402


def test_eligible_needs_folds_and_a_clean_ring():
    assert cg.eligible(ringzero(bump(24)))            # folds in the middle, clean ring
    assert not cg.eligible(np.zeros((2, 12, 12)))     # nothing to fix
    bad = ringzero(bump(24))
    bad[1, 0, 5] = 3.0                                # drag a border vertex across its neighbours
    assert not cg.eligible(bad)


def test_extras_of_an_unchanged_field():
    phi = ringzero(bump(24))
    e = cg.extras(phi, phi.copy())
    assert e['ring_max_move'] == 0.0 and e['rel_move'] == 0.0 and e['new_folds'] == 0
    assert e['distortion_mean'] == float('inf')       # the input is folded


def test_extras_measure_the_ring_and_the_identity():
    phi = ringzero(bump(24))
    e = cg.extras(phi, np.zeros_like(phi))
    assert e['distortion_mean'] == pytest.approx(2.0) and e['rel_move'] == pytest.approx(1.0, abs=0.05)
    moved = phi.copy()
    moved[0, 0, 3] += 0.25
    assert cg.extras(phi, moved)['ring_max_move'] == 0.25


def test_table_builds_from_a_capped_record():
    rec = dict(case='x', method='garanzha', hit_cap=True, own_success=False, wall_s=3600.0, certified=False,
               bilinear_n_neg_final=3, bilinear_n_below_final=5, bilinear_min_final=-0.2, l2_move=1.0,
               rel_move=0.5, ring_max_move=0.0, distortion_mean=float('inf'), new_folds=0,
               moved_frac_0p5px=0.1, move_p95_px=2.0, bilinear_n_below_init=9)
    assert 'hit cap' in cg.table_markdown([rec])
```

- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and see them pass** (`4 passed`).
- [ ] **Step 5: List the cases.** `.venv/Scripts/python.exe docs/superpowers/notes/feasible-side-scripts/compare_garanzha_2d.py --select` prints one line per eligible case (id, shape, cells below 0.01) and one summary line with the count of folded cases that are not eligible. Expected: the twelve of the table above, and 28 not eligible. Paste the output into the ledger.
- [ ] **Step 6: Smoke one small case end to end.** `--run fsp bowtie_7x7_shoelace`, then the same for `engine`, `garanzha`, `garanzha_unit`, then `--table`. Expected: four rows; the two Garanzha rows have `ring_max_move` 0. Lint as in Task 1.

### Task 4: Pre-register, run, tabulate (controller)

- [ ] **Step 1: Pre-register in the ledger, dated, before any comparison run:** the handoff's section 2 verbatim; the seven amendments; the case list from Task 3 Step 5; the frozen FSP settings; the parity line from Task 2; and these reading rules.
  - Scored: for each method, the number of cases certified at 0.01, the number certified at 0, the number capped, and wall time.
  - Reported, not scored: `l2_move`, `rel_move`, the share of pixels moved more than 0.5 px, and `distortion_mean`. Garanzha's method minimizes distortion and has no term for closeness, so it is expected to return a smooth map far from the input (`rel_move` of order 1) and FSP is expected to stay close and be more distorted. The size of the gap is what is being measured.
  - A row whose `ring_max_move` is not 0 is marked: that method solved the problem with a different border.
  - No setting changes after the first run; a second configuration is a new, labelled row.
- [ ] **Step 2: Confirm the box is idle** (no chain from 2026-11-17 still running; no other heavy Python).
- [ ] **Step 3: Run, one process at a time:** for each case in `--select` order, `fsp`, `engine`, `garanzha`, `garanzha_unit`. 48 runs; bounded by 48 hours at the cap, expected well under two.
- [ ] **Step 4: `--table`** into `benchmarks/output/feasible_side_2d/table.md`: one row per case and method (cells below 0.01 in; certified at 0.01; certified at 0; cells below 0.01 out; minimum; new folds; share moved > 0.5 px; 95th percentile move; `l2_move`; `rel_move`; `ring_max_move`; `distortion_mean`; wall; capped or not), then one summary line per method.
- [ ] **Step 5: Check the engine rows against the tracked canonical results** (`docs/paper/results/2d_canonical/`, config `isqp_l2`, same case ids): each case certified there must be certified here. A mismatch is investigated before the table is read.

### Task 5: Write-up

**Files:**
- Modify: `docs/superpowers/notes/2026-11-17-3d-review-feasible-side-projection.md`

- [ ] **Step 1:** add subsection 5.7, "Against Garanzha's foldover-free maps (2D)": the protocol in six lines (rule for the cases, the transcription and its parity line, both unit conventions, cap, one run at a time, both thresholds), the table, and a reading that keeps three things apart: what each method certified, what each cost, and how far each moved the field. State the scope in one sentence: 12 of the 40 folded small cases have a border a fixed-boundary method can keep.
- [ ] **Step 2:** replace the T2 status line in section 7a with the outcome and the ledger's path; add the three scripts to the table in section 9 with their rerun commands; update section 0.
- [ ] **Step 3:** update the memory note `feasible-side-barrier-probe-3d.md` (the T2 lines).

## Added during execution (2026-11-18)

**Task 1b: the Newton phase keeps the volume curvature.** Task 4's first pass found that FSP aborted on
3 of the 12 cases (`RuntimeError: Factor is exactly singular`). The cause was established before any
change: the Gauss-Newton matrix dropped the barrier-weighted curvature of the simplex volume, so slacks
decayed onto the wall. The fix adds the positive semi-definite part of that term per active simplex
(`vols_hess` on both meshes; projected Newton). It amends the "frozen FSP settings" above, changes 3D
results in about the fifth digit, and replaces Task 1's two bit-for-bit 3D tests by "certified, no
farther from the input than the Gauss-Newton result, bit-equal to a new baseline". Brief, root-cause
report, rulings (R10 to R12) and both passes of the FSP rows are in the ledger folder
(`task-1b-brief.md`, `debug-fsp-singular-report.md`, `progress.md`). Results: the note, section 5.7.

Also during execution: Task 1's far-field assertion was relaxed to the script's 1e-13 px cutoff
(ruling R7); the comparison ran while another job shared the machine, so its timings are provisional
and a second, idle pass is owed (ruling R8); Task 5 was written by the controller and fact-checked
by a reviewer (ruling R13).

## Added during execution (2026-11-18 afternoon to 2026-11-19)

The comparison of this plan was finished on 2026-11-18. The same ledger then carried three further
changes to the research solver, each with its own brief, implementer, reviewer and review package in
the ledger folder. They are recorded here so that the plan and the branch history agree.

**Task 6 (commit 022cfe1): a multiscale start as an option, the curvature term assembled in chunks,
a census that works in slabs.** Why, and what it showed: the note, section 5.9. Brief
`task-6-brief.md`.

**Task 8 (commit c003b88): the default stopping tolerance is 1e-3 for 3D fields.** Gate G2 of the
ledger, with its rule written before the run: on the sixteen 3D artefacts 1e-3 certifies all, takes
45 % fewer Newton steps and ends at most 0.56 % farther. 2D keeps 1e-5 until its own run (ruling
R23). The note, section 5.10. Brief `task-8-brief.md`.

**Task 9 (commit 026a9bd): a Newton step whose memory scales with the moving set, with no change in
any result.** Checked by the implementer on eleven inputs (the old file against the new one, exactly
equal) and by the controller on fourteen gate artefacts against the gate's own outputs (bit for
bit). Brief `task-9-brief.md`.

There is no Task 7: the number was kept for a tolerance proportional to the barrier weight, which
its probe ruled out (ledger, rule G1).

**Task 10 (commit dd42e79, 2026-11-19): a 3D field solved slab by slab along z.** Two arguments of
`fsp_local` (`init=`, a certified field to start the Newton phase from; `fixed=`, vertices that
never move) and a driver `fsp_slabs` (`slab=N` on the command line): per barrier level the planes
are cut into slabs, each slab is solved by `fsp_local` with every other plane held, and the cuts
move by half a slab on every other level. Off unless asked for; with the arguments absent the
solver returns the same bits as before. Why: on the raw half volume the folds of all bands join
into one region with one step length, and no barrier level converged in seven hours (the note,
section 7a, from "T1 raw at half depth" to "The slab driver"). Checked by the controller on the
sixteen gate artefacts with no new argument (bit for bit against gate G2's outputs) and on the
sub-slab against the probe driver's array (bit for bit). Brief `task-10-brief.md`; rulings R25 to
R27 and the probes S, E0 to E5 and P are in the ledger.

**Second whole-branch review and its fix wave (commit 5325f02, 2026-11-19).** The first
whole-branch review ended at 10266aa; Tasks 6, 8, 9 and 10 came after it. An Opus reviewer read the
code of that range and the whole solver: certificate sound on every path; two Important findings
(a run cut by its budget could report a level it had not finished or not run; tests did not cover
budget cuts, the moved cuts of the second level or thin fields). One fix dispatch
(`final2-fix-brief.md`), one scoped re-review (all addressed), and the controller's bit-for-bit
checks again (sixteen artefacts, the slab run). Rulings R28 and R29 park what was left.

## Added during execution (2026-11-20)

The full raw volume was run slab by slab with the code of 5325f02 on 2026-11-19/20: certified and
close, 11.2 hours in one thread (the note, section 7a, "The full raw volume, slab by slab"). Two
short runs on the band beside the first band followed (A1, A2; rulings R32 and R33: no driver
change), and two queued runs were set aside with reasons (R35).

**Task 11 (commit 90848f7, 2026-11-20): the slabs of one colour at the same time.**
`fsp_slabs(..., workers=1)` and the command-line key `workers=N`: with `workers` above 1 the slabs
of one colour (every second slab) are solved in that many processes; they share no plane, so the
result is that of the sequential order, bit for bit. Off by default; `workers=1` runs the old
loop with no pool, and `fsp_local` is untouched. Why: the user filed speed work for after the
deciding tests, and the full-volume run measured the basis (the full and the half-volume run
agree bit for bit on planes 0 to 155) and the prize (11.2 hours against a floor of 3.9 hours).
Brief `task-11-brief.md`; ruling R34; review clean with four Minor findings recorded in the
ledger. Checked by the controller: the sub-slab in sequence against the stored array (bit for
bit); a 96-plane raw cut with two and with four workers against the sequence (bit for bit, three
times); timing on that cut on an idle box: the Newton levels take 0.65 of the sequential time
with two workers and 0.48 with four (a slab solve runs 1.16 and 1.44 times slower than alone).
The full raw volume with four workers was started on 2026-11-20 07:19 as the measurement at
scale; its result goes into the note and the ledger.

That run was lost at 11:59, 4 h 40 min in: one worker was refused 166 MB while the machine sat
at its commit limit (another project's test runs share the machine; free memory was 19 GB). Up
to there it was the sequential run to the last digit (the start, the first level, 40 of 90 slab
solves), and the first level took 0.54 of the sequential time.

**Task 12 (commit dfea50b, 2026-11-20): a refused allocation must not lose a run.**
`_again_if_refused(solve, what)` with `MEM_TRIES = 6` and `MEM_WAIT = 120.0`: when the system
refuses an allocation (MemoryError) in the start, in a slab solve or in the report after a level
of `fsp_slabs`, the driver waits and does that step again, then raises as before. A slab solve is
repeated from its inputs, so the result cannot change; without a refusal nothing changes, and
`fsp_local` is untouched. Brief `task-12-brief.md`; ruling R37; review clean with two Minor
findings recorded in the ledger; three tests (49 in the file). Not built: resuming a run from its
last saved level. The next long run is a second brain, B0032, raw, with four workers (ruling
R38), started 2026-11-20 12:17; the comparison of the final B0039 field with four workers stays
open.

**Task 13 (commits ab0f9c0 and bac3092, 2026-11-20; asked for by the user: "add resume
capabilities"): continue a run from its last finished level.** `fsp_slabs(..., resume=(field,
finished levels, counters, seconds used))` and `resume=1` on the command line of a slab run:
the run continues from the field and the record its earlier run saved after its last finished
level and ends on the field of an uninterrupted run, bit for bit. `_saved_run` reads the pair
and refuses one that is not the state after a finished level of this input and these options
(another input, other options, a last level cut by its budget, a field that is not the one of
the last record; the record's census is taken again for that, so records written before this
task can be continued too). A report now writes both files beside their places and moves them
there back to back, and the record under its temporary name is taken when a run ended between
the two moves. Without `resume` nothing changes, and `fsp_local` is untouched. Brief
`task-13-brief.md`; rulings R39 (the design calls) and R40 (the three Minor findings of the
review fixed in one round); review clean after that round; nine tests (58 in the file).
Checked by the controller on the 96-plane raw cut (`run_task13_check.sh`): a four-worker run
killed by its process id inside its third level and continued in sequence ends on the
uninterrupted run's field (same sha256) with the same records; so does a copy of the killed
state without recorded options, continued with four workers. Not built: units finer than a
level; continuing a run that was cut by its budget.

**Results and one more task (2026-11-20 evening to 2026-11-21).** The B0032 run finished
certified and close: the rule of the B0039 run is met on a second brain (note 7a, "A second
brain: B0032"); it met eight refused allocations and Task 12 carried it through all of them.
The lost B0039 four-worker run was then continued with Task 13 from its saved level: its second
level is the sequential run's in every recorded value, and at that level's report the run
ended, because the machine's backup client was reading the saved field and Windows refuses to
replace a file another program holds open (it held that file for two hours and six minutes).

**Task 14 (commits 395368d and 09a085f, 2026-11-21): a report never needs a file that another
program may be holding.** No step of a report that must succeed replaces, overwrites or removes
an existing field file. `main`'s report saves the field as `<tag>.saved.<random>.npy`, commits
by moving the small record, which names that file (key `field`; that move is tried again on a
refusal, `FILE_TRIES = 6`, `FILE_WAIT = 10.0`), then tries once to move the field onto
`<tag>.npy` and leaves it where it is when refused; saved files that are no longer the field
are removed when the system allows. `_saved_run` reads the field the record names (else
`<tag>.npy`) and takes a record from its temporary name when that record is whole. A run whose
result is not at `<tag>.npy` ends with exit status 3 and says where the result is; `resume=1`
puts it in place later. The solver is untouched. Brief `task-14-brief.md`; rulings R43 (the
design, and why waiting or skipping a save are not remedies), R44 (the level already solved is
continued from a copy, not solved again) and R45 (one finding of the review fixed in a round:
a refused allocation while a temporary record is tried must come out, not be taken for a
damaged file); review clean after that round; six tests (64 in the file). Checked by the
controller on the 96-plane raw cut with a second process really holding the field file
(`run_task14_check.sh`): the four-worker run goes through every level and ends with exit
status 3, its saved field the reference bit for bit; `resume=1` while the file is held ends
the same way; after the release it ends with 0 and `<tag>.npy` is the reference. Not built:
taking over a first report that ended before its commit (the start is redone).

## Added during execution (2026-11-23)

**The third whole-branch review (Tasks 11 to 14, range 5325f02..09a085f, opus) and its fix wave
(Task 15, commit 5d5d57a).** Verdict: ready to be relied on for long runs, with fixes; no
Critical finding; the save and resume protocol sound on every path. One Important finding: a
refused allocation on this process's side of a slab step (the log line; a slab on its way to or
from a worker; a broken pool) still ended a run. The fix wave (brief `task-15-brief.md`, F1 to
F8, fifteen tests; rulings R48 to R50): the log line is made again; a `MemoryError` from a slab's
result hands that slab over again and a `BrokenProcessPool` replaces the pool and hands over the
slabs without a result (`MEM_TRIES` tries, `MEM_WAIT` before each); a report made twice writes
its level once; only a missing or damaged temporary record is passed over, with a line that
says so, and it is removed afterwards; `resume=` must be 0 or 1 and a slab run without it refuses
to start where `<tag>.json` exists; the saved field and the record are flushed before the commit
move; an unreadable field is a one-line refusal. One scoped re-review (opus): all findings
addressed, no new Critical or Important breakage; two Minor points parked (R52: a refusal raised
by `submit` itself is mishandled; R53: three tests weaker than they look), to go with the next
reviewed change of `fsp_slabs`. Tests: 77 in the file, 91 with the other two. Both real-data
checks pass on 5d5d57a (`run_task13_check.sh`, `run_task14_check.sh`).

**Speed (user, 2026-11-23: "I just want FSP optimized in general").** Every change of the
solver's numbers goes through a gate written before its run and then into the branch as a
reviewed task (R54). Measured so far (note, section 7, the entries of 2026-11-23): where the
time of a full volume goes; a schedule sweep (three levels pass their rule, two do not pay);
the refined step length (22.5 % fewer Newton steps at the same distance on six probe fields);
three rejected ideas (a relaxed slack rule; a trust term; a penalty on the tetrahedra a step
would crush). Planned tasks, in order, each behind its gate:

- **Task 16: the step length refined beyond halving** (`refine=`; gate G3 on the sixteen
  artefacts first; with it, whether three levels become the default). **DONE 2026-11-23,
  commit 3878fe5.** Gate G3: two refining trials pass (17.3 % fewer Newton steps over the
  sixteen artefacts, every run certified, no field more than 0.05 % farther); three levels
  do not (one field 1.5 % farther against a bound of 1 %) and stay an option. In the branch:
  `fsp_local(..., refine=None)`, `Mesh3.refine = 2`, `Mesh2.refine = 0`, `refine=` on the
  command line; with it the two parked points of the third review (R52: a hand-over that
  fails in `submit` keeps the rest of its colour; R53: three tests strengthened). Brief
  `task-16-brief.md`; task review: spec compliant, approved. Tests 99 (85 + 8 + 6). Check on
  real data (`run_task16_check.sh`): the commit gives the gate's arrays bit for bit with the
  refinement on and off (33 comparisons); the 96-plane cut slab by slab needs 320 Newton steps
  where it needed 441.

**numba is allowed (user, 2026-11-23: "You may") and installed in `.venv`** (0.67.0 with
llvmlite 0.49.0, the versions of `uv.lock`). That changes the order of what was planned: the
start and the reports get cheap through compiled kernels before any change of algorithm is
needed for them. Planned, in order, each numbers change behind its gate:

- **Task 17: compiled volume kernels** (numba optional; the same bits as NumPy). The dot
  product of the volume is written out in the order `np.einsum` uses today,
  (first + third) + second, in the NumPy path and in the kernel alike. Call sites: the trial
  volumes of the step-length loop, the start, the check of a given start. Measured on the
  prototype: 18 to 27 times faster, bit for bit. **DONE 2026-11-23, commit 57e314a** (brief
  `task-17-brief.md`; task review: spec compliant, approved; tests 104 = 90 + 8 + 6). Check on
  real data (`run_bits_check.sh task17 57e314a`): 33 comparisons with the earlier arrays, all
  the same bits. On a quiet machine the sixteen artefacts take 34 % less time and the
  96-plane cut slab by slab 26 % less (its start 11 s against 35 s).
- **Rejected on the way (2026-11-23): schedules that start at a larger barrier weight.** The
  first level takes its 40 to 60 steps at any weight; a larger first weight only adds
  levels (25 to 60 % more Newton steps on four fields).
- **Task 18: the compiled curvature term** (closed form through the singular values of the
  edge matrix in the nine coordinates orthogonal to the translations; equal to the 12 x 12
  eigendecomposition to 6e-15 and 12 times faster on the prototype) and one assembly of the
  Newton matrix. Results change at rounding level: gate on the sixteen artefacts first.
  **DONE 2026-11-23, commit 7aadc71** (brief `task-18-brief.md`; task review: spec compliant,
  approved; tests 110 = 96 + 8 + 6). Gate G4 (two runs): every run certified, no field more
  than 0.008 % farther, 32 % less wall on a quiet machine; its step clause was met under
  ruling R61 (one artefact's step count scatters by 25 for noise of 1e-12 px in the input,
  in both arms). With it: the step-length loop recomputes only the regions it tries again
  (the same bits, 8 % less wall); `FSP_COMPILED=0` forces the NumPy path; the record's head
  says which path made it; resume compares the input's smallest volume to nine digits
  (R60). Checks on real data: the NumPy path gives the earlier arrays bit for bit (33 of
  33); the compiled path gives the gate's arrays bit for bit (16 of 16); the 96-plane cut
  slab by slab takes 128 s with one process and 87 s with four workers (373 s that morning).
- **Rode on Task 18's gate and were rejected, each by its own rule:** a 3 x 3 block
  preconditioner; the start giving a vertex up after ten halvings; a warm first trial
  length; linear solves stopped at 1e-2; at most 60 CG iterations.
- **Task 19: hold a region whose step gains nothing for the rest of the level** (the cause
  of levels that creep to their cap, found with a per-step diagnostic; gate G5,
  `speed_probes/run_gate5.sh`, first). In the solver as a per-mesh factor of the stopping
  tolerance, like `refine`: a tenth in 3D, off in 2D until gated there. **DONE 2026-11-23,
  commit 18efaeb** (brief `task-19-brief.md`; task review: spec compliant, approved; tests
  115 = 101 + 8 + 6). Gate G5 on a quiet machine: 6.7 % fewer Newton steps over the sixteen
  artefacts, half the passes of the step-length loop, 4.8 % less wall, no field more than
  0.03 % farther; the step count of the raw block over five perturbed copies 83 to 101
  where it was 103 to 126; on the 96-plane cut slab by slab 311 steps for 320 and the same
  wall. The first version of the stop set a flag that does not hold a region and saved
  nothing; the second holds its vertices through the mask of fixed vertices. Check on real
  data (`run_task19_check.sh 18efaeb`): 23 comparisons with the gate's arrays and, with
  `hold=0`, with the arrays from before, on both paths: all the same bits.
- **Task 20: the whole on a volume**: one full raw volume (B0039) with four workers on commit
  18efaeb, with the load log beside it (`run_raw_full.sh B0039 0 18efaeb 4`,
  `benchmarks/output/feasible_side_raw_full_b0039/`). **DONE 2026-11-24 00:30:56, exit 0: the
  reading written before the run is met.** Certified (0 cells below the margin). 11,252 s =
  3.13 h against 22,947 s (0.49; bound 0.50); per phase 1,208 / 4,006 / 2,256 / 1,777 / 2,005 s
  against 2,444 / 7,464 / 6,202 / 3,493 / 3,344 s; Newton steps 2,753 against 3,354. Closer than
  the reference: L2 10,750.0 against 11,565.8 (the first band 0.929 of the reference's
  distance, its neighbour 0.832); the nineteen ordinary bands -0.016 % in all, at most
  +0.08 % each: the hold stands on a volume. Landmark residual median 0.154 px; closer than
  the no-pins route on 20 of 20 middle bands. The timing is not clean (the reference had
  the busier machine in its first half, this run in its last level). What bounds a volume
  now: the first band's two slabs in sequence are nearly the whole of the last three levels
  (5,969 of 6,038 s), each at the cap of 60 steps; the start is one process (1,208 s).
- **The fourth whole-branch review (Tasks 16 to 19, range 44d2702..18efaeb, opus) and its fix
  wave (commit 4922b04). DONE 2026-11-23.** Verdict: ready to be relied on for long runs,
  with fixes; no Critical finding (the step-length loop, the refining trials, the holds, the
  compiled volumes and the pool were each read for a path to a wrong or uncertified field:
  none). One Important finding: `resume=1` continued a record with the defaults of the day,
  silently (the cost named for R56). The fix wave (brief `final4-fix-brief.md`, F1 to F4,
  seven tests; ruling R62 replaces R56): the record holds `settings` (the `refine` and `hold`
  its levels run with); a continued run with a finished level must have the same ones or is
  refused with a line that names them; a record that holds the start only is not compared;
  the compiled path is reported, not refused; the pool's workers take `FSP_COMPILED` from the
  parent; the tests of the compiled path are skipped under `FSP_COMPILED=0`; an assert on
  the rows of `vols_into`; a 2D test of `hold`. One scoped re-review (sonnet): all findings
  addressed, nothing new at Critical or Important. Two Minor points not taken (R63). Tests
  120 (106 + 8 + 6). No number changed (sub20 and cluster at the defaults: gate G5's arrays
  bit for bit). Found afterwards and ruled, not fixed (R64): records made by the commits
  3878fe5 to 18efaeb hold no settings although they ran with the new defaults; the only
  unfinished one is the run of Task 20.
- **Task 21: two compiled pieces that change no bit** (chosen from two profiles made after
  Task 20; note, section 7). (A) The halving loop of the start (`_inflate_loop`): the same
  sets found with marks in place of sorted id lists; prototype 5.7 times faster on the first
  96 planes, the same field bit for bit. (B) The matrix product of the CG on 3 x 3 blocks
  (`_bsr3_matvec`, `_block_operator`): every row summed in the order SciPy's CSR product
  sums it; prototype 1.5 times faster, the CG 17 % faster, the same bits; taken only for a
  canonical block with a multiple of three unknowns. Brief `task-21-brief.md`. **DONE
  2026-11-24, commit b1865dc** (task review: spec compliant, approved; tests 125 = 111 + 8 +
  6). Check on real data (`run_task21_check.sh b1865dc`): 23 comparisons with stored arrays
  on both paths, all the same bits. On a quiet machine the sixteen artefacts take 202 s
  against 233 s (-13 %) and the 96-plane cut slab by slab 112 s against 131 s (-15 %; its
  start 2.9 s against 10.4 s).
- **Task 22: the full raw B0039 volume on b1865dc**, four workers
  (`run_field_full.sh raw_full_b0039_b1865dc ... B0039 0 b1865dc 4`,
  `benchmarks/output/feasible_side_raw_full_b0039_b1865dc/`). The reading (ledger): the field of
  Task 20 bit for bit and every recorded value the same; the start at most 350 s; the
  whole at most 10,100 s on a like machine. **DONE 2026-11-24 03:45, both met:** the same
  sha256 (406ca89897197128...), 108 of 108 recorded values per level and 90 of 90 slab
  lines the same; start 184 s (1,208 s in Task 20); the whole 8,950 s = 2.49 hours (11,252 s;
  the two levels with a like machine load 0.92 and 0.93 of Task 20's, a like-for-like whole
  about 9,500 s). The first band's two slabs in sequence are 5,028 of the 5,081 s of the
  last three levels; without that wait a volume would take about 1.6 hours (estimate).
- **The fifth whole-branch review (Tasks 21 and 23, code commits 4922b04..c092936, opus) and its
  fix wave (commit bb715b7). DONE 2026-11-24.** Verdict: ready to be relied on for long runs,
  with fixes; no Critical finding (the start's compiled loop is the NumPy loop set by set;
  the slot assembly is the old matrix on the free unknowns in every state; the solve splits
  the regions as before; memory nowhere clearly worse). One Important finding: neither a
  record nor the hand-over to a worker said which version of the code made a level. The fix
  wave (brief `final5-fix-brief.md`, F1 to F7; rulings R67 to R69): `CODE` (twelve hex digits
  of the file's sha256, line ends as LF) in the head and in every level's record; `resume=1`
  reports another version and continues; `_solve_slab` refuses a parent of another version;
  the docstring's paragraph on limits and memory; a test that crosses the chunk boundary of
  the assembly; small tidy-ups. One scoped re-review (sonnet): all seven findings addressed,
  nothing new. Tests 132 (118 + 8 + 6). No number of the solver changes. Gate G6 therefore
  runs on bb715b7.
- **Gate G7: a lower limit on the CG iterations of a linear solve** (no code: `cg=` on the
  command line; `speed_probes/run_gate7.sh`). The rule is gate G4's for that arm. **DONE
  2026-11-24:** `cg=100` meets every clause on the sixteen and on the cut (steps +0.8 %,
  worst distance +0.097 %, time -13.1 % and -10.6 %); `cg=60` fails on the steps (+8.9 %,
  bound 3 %); `cg=30` leaves B0304_moderate at L2 204 for 23. On that crop trouble starts
  between 60 and 70. **Second stage** (ruling R65: the full volume itself, `cg=100` on
  b1865dc, four workers; `benchmarks/output/feasible_side_raw_full_b0039_cg100/`): **DONE
  2026-11-24 06:27, NOT MET.** Certified; 7,391 s against 8,950 s (0.83); the twenty ordinary
  bands within 0.14 % of Task 22's; but the first band +1.76 % and its neighbour +8.34 %
  (bound 1 % each). The default stays 200; `cg=100` remains an option for fields without
  such a band.
- **Task 23: one compiled assembly of the Newton matrix on the compiled 3D path** (the
  candidate formerly named G6 below; prototype `speed_probes/assemble_probe.py`: 0.9 s for
  3.3 s of a 9.3 s step on the first band's slab, the same matrix to 7.5e-16). The element
  matrices go straight into 15 block slots per free vertex (`Mesh3.slot`, `_scatter`,
  `assemble_slots`, `solve_slots`); the NumPy path, 2D and `inplane=1` keep their code and
  bits; `_block_operator`, the blocks guard of `solve_blocks` and the compiled branch of
  `curvature` become unreachable and go. Brief `task-23-brief.md`, base f60ef91.
  IMPLEMENTED 2026-11-24 04:37, commit c092936 (task review: spec compliant, approved; 126 tests; three minor points deferred to the whole-branch review). Ruling R66: committed before its gate, reverted if the gate
  fails.
- **Gate G6: Task 23's commit against b1865dc** (`speed_probes/run_gate6.sh bb715b7 b1865dc`; the
  reading is in the ledger, written before the code): every run certified; no artefact
  more than 0.05 % farther; Newton steps within 2 % without block_z24, and block_z24 on
  five perturbed copies within 10 % of the mean; the NumPy path and the pool unchanged bit
  for bit; time at least 5 % below on the sixteen, 8 % on the cut's levels, 15 % a step on
  the first band's slab. **DONE 2026-11-24 06:51: PASSED on every clause** (quiet machine):
  902 against 902 Newton steps on the sixteen, worst distance +0.015 %, 200.1 -> 133.1 s
  (-33.5 %); the cut 112 -> 75 s (levels -34 %); the first band's slab 9.5 -> 7.0 s a step
  (-26 %); block_z24's copies mean 83.8 against 87.0 steps; the NumPy path and the pool
  bit for bit. The assembly stays; the scripts of bb715b7 are in the main checkout.
- **Task 24: a full raw B0039 volume on bb715b7 (`benchmarks/output/feasible_side_raw_full_b0039_bb715b7/`).
  DONE 2026-11-24 08:54, MET:** certified; 7,126 s = 1.98 h against 8,950 s (0.80; levels 0.78 to
  0.80); the ordinary bands within 0.03 %; the first band 1.15 % and its neighbour 0.70 %
  closer. Exit status 3 (the backup client held the field's file): the result is the saved
  file the record names until `resume=1` has put it in place. The rule was: four workers,
  against Task 22: certified; no ordinary band more than 0.1 % farther; the first band
  and its neighbour not more than 1 %; at least 12 % less time on a like load.
- **Task 25: the CG loop of the compiled 3D path, compiled** (`_pcg`: SciPy's cg statement
  for statement in one kernel; `solve_slots` calls it; the profile of bb715b7 has the CG
  at 55 % of a first-band step, 37 % of it SciPy's own lines and the preconditioner).
  Brief `task-25-brief.md`, base 8e4eaa0. **IMPLEMENTED 2026-11-24 07:10, commit 7400eeb**
  (ruling R71 on one assertion of the brief; task review: spec compliant, approved; 134
  tests; two minor points deferred). Ruling R70: reverted if its gate fails.
- **Gate G8: Task 25's commit against bb715b7** (`speed_probes/run_gate8.sh 7400eeb bb715b7`;
  the reading is in the ledger, written before the code): gate G6's rule with wall bounds
  of 5 % on the sixteen and the cut and 10 % a step on the first band's slab; a third
  arm for information, the CG's blocks in single precision (`make_single.py`). **DONE
  2026-11-24 09:21: the compiled loop PASSED on every clause** (822 against 818 steps without
  block_z24; worst distance +0.016 %; the sixteen 134.8 -> 126.5 s; the cut 75 -> 70 s; the
  first band's slab 6.9 -> 5.7 s a step; the NumPy path and the pool bit for bit). The
  single-precision arm is NOT a candidate (5.5 % on the first band's slab against a bound
  of 8 %; 3.9 % slower on the sixteen). Task 25 stays.
- **The sixth whole-branch review (Task 25, opus) and its fix wave (commit 66bf8a5). DONE
  2026-11-24.** Verdict: ready, no Critical or Important finding. Fix wave of three minor
  points (brief `final6-fix-brief.md`, ruling R72): `error_model='numpy'` on `_pcg` (a
  division by exactly zero gives nan as in SciPy where it would have raised), two
  docstring re-wraps, `cg_max` checked at entry. Scoped re-review clean; the sixteen and
  the cut give gate G8's arrays of 7400eeb bit for bit; tests 136. The scripts of 66bf8a5
  are in the main checkout.
- **The seven speed options (the user, 2026-11-24: "Investigate all of these.")**; ledger
  section "the program", note section 7. Measured: (1) a multigrid V cycle as the CG's
  preconditioner (grid boxes, block Gauss-Seidel, no library): 5 iterations do what the
  200 diagonal ones do, about five times cheaper on the hard slab: switch `make_mg.py`,
  gate G9 (`run_gate9.sh 66bf8a5`: arms of 3, 5, 8 iterations and a stop on the
  gain; bounds 0.2 % in distance, 3 % in steps, 25 % in time a step on the first band's
  slab). **GATE G9 RUN ON THE LOADED MACHINE (15:08; clauses that do not depend on load,
  R74): NO ARM MEETS EVERY CLAUSE** (8 cycles meet the sixteen and the cut and miss the
  perturbed copies of the raw block by 2.2 points; nothing adopted). The quiet run of the
  same gate (15:55) gave the walls: the sixteen -18 to -27 %, the cut 0 to -12 %, the first
  band's slab 5.8 -> 3.5 to 3.8 s a step; with them no arm passes either. The logs show the
  gate's pieces are SMALL systems, where the diagonal CG at its cap is near exact: 8
  cycles are cheaper there but not more accurate, and the step counts wander; the
  multigrid is cheaper AND at least as accurate on the LARGE systems of a volume only. DONE
  SINCE: the switch for large systems only (`make_mg2.py`: `FSP_MG_MIN`); two probes on the
  quiet machine (`large_batch.sh`, 16:01 to 16:32): stronger cycles (W, a scaled coarse
  correction) do not help where it would matter: the plain cycle stays; on full-width
  slabs ordinary ones take the same steps to the same distance in 20 to 32 % less time,
  and the first band's slabs take steps a third cheaper that go about twice as far; 12
  cycles chosen by the rule written before. **M1, THE FULL VOLUME WITH THE MULTIGRID: DONE
  2026-11-24 18:07; certified and closer; its time clause NOT shown** (`env FSP_MG=12
  FSP_MG_MIN=150000 bash run_field_full_mg.sh raw_full_b0039_mg12 ... B0039 0 66bf8a5 4` ->
  `benchmarks/output/feasible_side_raw_full_b0039_mg12/`; reading in the ledger, 16:33; result
  18:10, re-read against Task 27 at 19:54): certified; the first band 16.2 % closer (8,879
  against 10,600; landmarks median 3.68 against 3.95 px), its neighbour 6.1 % closer, the
  ordinary bands within 0.1 %; the same number of Newton steps. Time against Task 27 (the
  same code without the switch): 5,197 against 5,855 s; the four levels -19.3, -7.8, -22.5,
  +13.4 %, -11.7 % in sum, with M1 on the busier machine by 14 to 29 points of total CPU
  on every level: a lower bound (the clause asks 15 % under like load; no level
  qualifies). CORRECTED 19:54: the first reading ("-27.8 % in sum, met a fortiori, ruling
  R77") compared with Task 24, which is older code without the compiled CG loop; R77's
  verdict is withdrawn. **The multigrid goes into the branch all the same, as an option
  that is off by default (ruling R79: the first band's distance alone is reason enough,
  and off keeps every bit): Task 28, gate G10 and Task 29 below, their bounds unchanged.**
  **The clean time came from the confirmation volume V (below, done 23:23): 4,143 s
  against Task 27's 5,855 s under like load, -29 % of a run, the same field as M1 bit for
  bit.**
  (2) no early-stop point exists (a hard
  slab's gain is linear in its steps): a lower cap is the user's trade; (3) everything
  outside the solve and the assembly is 38 to 51 % of a step (clean clock, 15:10): the
  next candidate (a compiled step-length loop); (4, 5, 7) symmetry, threads and the
  graphics card: **KEPT OPEN on the user's word (14:20: "I still want them considered")**;
  clean seconds and what each saves in the note (section 7, "second part"): the card
  about -40 % of a volume on today's solver and about 10 % of a step on top of the
  multigrid; symmetry -12 to -15 % and about 2 %; threads about -5 % and nothing as
  prototyped; (6) a schedule by dependencies: -17 % in a
  model, at the price of the unit of saving: not decided. Measured the same afternoon:
  a volume with four workers is bound by memory traffic (the hard slab's steps run 2 to
  3 times slower inside the volume than alone).
- **Task 27: a full raw B0039 volume on 66bf8a5**, four workers, identity start, against
  Task 24 (reading in the ledger, written 11:56: certified; ordinary bands within 0.1 %;
  the first band and its neighbour within 1.5 %; at most 6,770 s on phases with a like
  load). **DONE 2026-11-24 19:48 (18:10:41 to 19:48:15, exit 0), its reading MET**
  (`run_field_full.sh raw_full_b0039_66bf8a5
  benchmarks/output/feasible_side_inputs/b0039_raw_full.npy B0039 0 66bf8a5 4` ->
  `benchmarks/output/feasible_side_raw_full_b0039_66bf8a5/`): certified; 5,855 s against 7,126 s
  under like load on every level (levels 2,360 / 1,354 / 1,019 / 941 s; -18.2 % in sum:
  the compiled CG loop on a volume); the same field (ordinary bands within 0.1 %, the
  first band -0.001 %, its neighbour +0.42 %, landmark median 0.1534 px). Rulings R75
  (15:26: held back so the probes on large systems could run first on the quiet machine)
  and R76 (16:33: the multigrid volume first, since it can still be read against Task
  24 if only one of the two gets a quiet window). It is the reference M1 is read against
  (above) and, since Task 28 keeps 66bf8a5's bits with the option off, the "off" arm for
  Task 29.
- **Task 28: the box multigrid for the large linear solves of the compiled 3D path, as an
  option** (`mg=K` iterations, `mg_min=N` unknowns from which a large part takes it;
  `Mesh3.mg = 0`: OFF by default; brief `task-28-brief.md`, written 2026-11-24 18:23 while
  Task 27 ran). The switch copy's kernels and functions statement for statement
  (`_gs_sweep`, `_coarsen`, `_restrict`, `_prolong_add`, `_mg_build`, `_mg_cycle`, `_mg_pcg`),
  `solve_slots` with a fall-back to the diagonal CG when a set-up fails, the option from
  `fsp_local` through `fsp_slabs` to the command line, its own counter (`mg`) in every
  record, `mg` and `mg_min` in the record's settings and in the checks of `resume=1`, an
  explicit `mg` refused where the multigrid does not exist (2D, `inplane`, the NumPy
  path), ten tests. With the option off every path keeps its bits. **DONE 2026-11-24 20:06:
  commit 58f2a4c** (BASE 96f8683; implementer and task reviewer: sonnet; two sentences of
  the brief corrected first, so that the module docstring states the time against Task
  27): the task review clean, two minor points deferred to the whole-branch review (two
  long docstring lines; a traceback where the other command-line checks print a message);
  145 tests; `CODE` f70ead8d09e5; a smoke run on a crop: the bits of the measured switch
  copy with the option on, the bits of 66bf8a5 with it off.
- **Whole-branch review 7 (Task 28; opus, read-only beside the gate). DONE 2026-11-24
  20:19: "ready to rely on"**, no critical or important finding, seven minor ones
  (requirements `final7-requirements.md`, package `review-final7-66bf8a5..58f2a4c.diff`). ONE
  FIX WAVE, brief `final7-fix-brief.md`, **DONE 2026-11-24 23:38: commit b2c2c0c**
  (dispatched 23:28, after the confirmation volume ended; FIX_BASE d22e909; implementer
  and re-reviewer sonnet; report `final7-fix-report.md`, package
  `review-d22e909..b2c2c0c.diff`; 151 tests; the one scoped re-review clean, every finding
  addressed; one minor ruled, R85: a negative `mg_min` is refused even with the multigrid
  off): the multigrid CG
  ends on a breakdown without
  raising; a bad `mg` or `mg_min` is refused before the start; a test that the coarse
  correction matters; two docstring sentences; the wait after a refused allocation moves
  behind its `except` block (so the failed try's arrays are released while it waits),
  with a test of a refusal inside the multigrid's set-up. Left as they are (ruling R81): a
  silent breakdown, the key order of a resumed record's counters, the long docstring
  lines, the test keyed off 14 planes. Then one scoped re-review. Mine, when no timed run
  is on: the memory of the set-up on a large system (tracemalloc).
- **Gate G10: DONE 2026-11-24 21:00:49, nothing failed, one timing unread** (ledger 21:02).
  (a) met; (b) met bit for bit on both pieces; (c) met in its letter, but no part of the
  sixteen or of the cut reaches 150,000 unknowns, so its pool piece ran without the
  multigrid (owed: the cut with `mg=12 mg_min=0`, one process against four workers); (d)
  B0032: all three pieces closer and certified; seconds a step 20.9 % fewer on the quiet
  pair (hard_late); the hard_first pair ran while another program had the machine: UNREAD,
  owed on a quiet machine; (e) met.
- **The order now (rulings R82 and R84; R84 replaced R83 when the gate showed the machine
  being taken without notice):** **the confirmation volume V first, from 58f2a4c, BEFORE
  any default commit: DONE 2026-11-24 23:23 (22:13:27 to 23:23:24, exit 0), ALL FOUR
  CLAUSES OF ITS READING MET** (`wait_quiet_then.sh 10 30 6 -- bash
  run_field_full.sh raw_full_b0039_mg12_58f2a4c ... B0039 0 58f2a4c 4 mg=12 mg_min=150000` ->
  `benchmarks/output/feasible_side_raw_full_b0039_mg12_58f2a4c/`; queued 21:01:51, the wrapper
  waited 72 minutes for a quiet machine; ledger 23:27). It is one run for both
  branches of gate G10's rule (Task 29's reading, and the clean time owed either way):
  certified after every level; M1's field bit for bit (sha256 f3d444b2...); the levels
  1,620 / 927 / 740 / 679 s against Task 27's 2,360 / 1,354 / 1,019 / 941 s (-31.4, -31.6,
  -27.4, -27.9 %; 30.1 % shorter in sum, the bound was 15 %; total CPU 24.2 / 22.8 / 19.5 /
  24.3 % against 24.8 / 22.7 / 17.5 / 18.6 %: a like load on three levels, V on the busier
  machine on the fourth); the whole run 4,143 s = 1.15 h against 5,855 s = 1.63 h (-29.2 %);
  no failed set-up, no refused allocation. **The fix wave is done (b2c2c0c, re-review
  clean). THE GATE'S RE-RUN ON IT: DONE 2026-11-25 01:31, ALL MET** (reading in the
  ledger, 2026-11-24 23:38; results 00:58 and 01:32). The first queue (23:39,
  `after_fix7.sh`) never got three quiet minutes, so the run was split (ruling R86,
  `speed_probes/after_fix7b.sh b2c2c0c`): the comparisons of bits at once ->
  `benchmarks/output/feasible_side_gate10_b2c2c0c/` (option off = 66bf8a5's bits on the
  sixteen, the cut and three NumPy-path fields; option on = the patched copy; the four b
  pieces = the first gate's; the cut with `mg=12 mg_min=0`: four workers = one process,
  certified); the seconds behind the quiet wait -> `.../feasible_side_gate10_b2c2c0c_d/`
  (B0032: the first band's slab at the first level 10.73 -> 7.87 s a step, -26.7 %, both
  arms quiet: the unread timing; the ordinary slab -24.7 %; the last-level pair -20.2 % but
  not quiet, not read: its quiet reading of the first gate, -20.9 %, stands, ruling R87;
  the six d pieces = the first gate's bits). **Gate G10 all met and the volume all met:
  Task 29 below.**
- **Gate G10: is `mg=12` the 3D default?** **RAN 2026-11-24 20:10:02 to 21:00:49** behind the
  quiet-machine wrapper (`wait_quiet_then.sh 10 30 6 -- bash speed_probes/run_gate10.sh
  58f2a4c` -> `benchmarks/output/feasible_side_gate10_58f2a4c/`; its result two bullets below). (Reading in the ledger, 18:23, written before the
  task's code; ruling R78: the default is decided from the task's commit, not from the
  patched copy M1 ran). (a) option off = the stored arrays of 66bf8a5 bit for bit; (b)
  option on = the switch copy bit for bit on two pieces of probe E3; (c) the sixteen and
  the cut with the option on: certified, a changed field at most 0.2 % farther and within
  3 % in steps; (d) another brain (B0032 raw, three pieces: an ordinary slab, the first
  band's slab at the first level and at the last): at most 0.2 / 0.5 / 0.2 % farther, and
  at least 15 % fewer seconds a step on the two hard pieces on a quiet machine; (e) no
  failed set-up. All met: `Mesh3.mg = 12` in a commit of its own, then Task 29. (c) or (d)
  not met: the option stays off by default and the numbers go to the user.
- **Task 29: the full raw B0039 volume on the commit with the default on**, four workers,
  quiet machine. Reading: certified; M1's field bit for bit (if G10 (b) was bit for bit);
  against Task 27 the levels at least 15 % shorter in sum on levels with a like load. Not
  met: the default goes back to off. Added 19:54, no bound moved: if gate G10 leaves the
  default off, the full volume is still run once with `mg=12 mg_min=150000` on the command
  line (quiet machine, four workers, against Task 27): M1's time was read on a busier
  machine than its reference, and the clean number is owed either way. **Its reading was
  served by the confirmation volume V (ruling R82; "The order now" above): DONE
  2026-11-24 23:23, all met.** A default commit changes no bit of that run (the option on
  the command line and the default give the same solve), which one piece without an `mg`
  option then shows; no second volume is run for it.
- **Task 29, the commit: `Mesh3.mg = 12`, the multigrid as the 3D default for large linear
  solves** (brief `task-29-brief.md`, written 2026-11-24 23:44 and held until the gate and
  the volume were both met). One statement changes behaviour; `_mg_of` already gives 0 in
  2D, with `inplane` and on the NumPy path; the module docstring states what V measured;
  tests: the default where it exists, a run with no `mg` option taking it, the settings a
  record holds, a record from before the multigrid continued only with `mg=0` (two
  tests), a run with the multigrid not continued on the NumPy path. **DONE 2026-11-25
  01:58: commit eb7c2f0** (BASE a6efc28; implementer and task reviewer sonnet; 153 tests;
  `CODE` b6cdbabaa78e; verified by the controller; the task review clean: spec compliant,
  approved, two cosmetic minors; report `task-29-report.md`, package
  `review-a6efc28..eb7c2f0.diff`). The check after it (`speed_probes/after_default.sh
  eb7c2f0` -> `benchmarks/output/feasible_side_gate10_eb7c2f0/`, 01:43 to 01:58): with no
  option given the sixteen, the cut and three NumPy-path fields are 66bf8a5's bits; the
  cut's record names `mg 12, mg_min 150000`; one full-width slab with no `mg` option is the
  gate's piece with the option given, bit for bit. No whole-branch review for this task
  alone (ruling R88): it is part of the next one.
- **Probe I3a, the prototype, Task 30, whole-branch review 8, the volume V2: DONE
  2026-11-25 02:07 to 04:43; a back-to-back pair of volumes RUNNING since 04:47.** The probe
  met its rule (on the first band 8 of 9 full passes of a step only find out that a
  simplex objects). The prototype (`speed_probes/make_skip.py`, `run_skip_probe.sh`): the
  same bits and counters everywhere; quiet pairs 9.71 -> 7.69 s a step (-20.8 %), 5.16 ->
  4.00 (-22.5 %), 1.83 -> 1.68 (-8.2 %). **Task 30: commit 33e7cdf** (BASE 3f49d7a; brief
  `task-30-brief.md`; the step-length loop skips lengths its cubic clearly refuses;
  `SKIP_MAX`, `_det3`, `_refused_lengths`, `halv`; no result changes; 156 tests; task review
  clean; `after_skip.sh 33e7cdf`: all bits and counters the same). **Whole-branch review 8**
  (opus, 58f2a4c..33e7cdf): ready to rely on, five minor points; fix wave 1a56ab1 + eadc27f
  (rulings R90, R92), re-review clean. **V2** (eadc27f, 03:36 to 04:43): certified, V's
  field and counters bit for bit; 3,929 s against 4,143 s: its time clause (10 %) NOT MET
  (-5.2 % on the three levels that count); the same code's start ran 39 % slower than in
  V, so the pair is not clean (ruling R93: Task 30 stays; the volume gain is not
  established). **THE BACK-TO-BACK PAIR: DONE 2026-11-25 07:39, read 2026-11-29 14:02, its
  reading met on every clause.** `after_skip.sh eadc27f` (all bits and counters the same),
  ten quiet minutes, then V3 (eb7c2f0) and V4 (eadc27f) ->
  `benchmarks/output/feasible_side_raw_full_b0039_pair_<sha>/`: the start, the same code,
  243.0 and 243.1 s; both V's field bit for bit; 4,646 -> 3,855 s (1.29 h -> 1.07 h,
  -17.0 %), the levels -18.0 % in sum (-13.8, -16.7, -21.2, -26.5 %). The machine was in a
  slower state that whole night (V3 is V's computation and took 12 % longer, the start
  36 %), which is what made V2 look like 5 %; a volume is read only against a run of
  the same night with the same start time. The main checkout's script files are
  eadc27f's. **Next: a clock of one first-band step on eadc27f, then the next candidate
  from it** (the refining trials through the same filter; the set-up of the multigrid
  at every step; the bookkeeping of a step); open by the user's word: the graphics
  card, symmetry, threads; the user's call: a lower step cap. What the probe was, as
  planned:
  (ledger 2026-11-24 23:49 and
  2026-11-25 01:45; `speed_probes/make_pass.py`, `pass_probe.py`, `run_pass_probe.sh eb7c2f0` ->
  `benchmarks/output/feasible_side_edge_probe/pass_probe_eb7c2f0/`; started 01:59, counts
  only). After the multigrid a volume is bound by one hard slab's step on one core, and
  the step-length loop is about a quarter of that step (12 passes over the big region).
  Candidate: each simplex's volume along the step is a cubic, so the first length at
  which no simplex objects can be found from one compiled pass, and the direct kernel is
  run once at that length. The probe's rule (written before it ran): a prototype if, on
  both first-band pieces, the passes after the first are worth at least 3 full passes a
  step and at least 70 % of the simplices tried again are in regions where a simplex
  objected; dropped if they are worth less than 1.5. Then a gate, then a task. Still
  open by the user's word: the graphics card, symmetry, threads; a lower step cap is the
  user's call; the slab schedule needs a measured slow-down by number of busy workers
  before it is taken up.
- **The clock on eadc27f and the probe inside the multigrid: DONE 2026-11-29 14:10 to
  14:17** (`speed_probes/run_clock2.sh eadc27f`, `mg_parts_probe.py`; note, section 7). A
  first-band step is 6.24 and 3.09 s: linear solve 40 to 42 % (the multigrid's
  iterations 27 to 29 %, its set-up 5 to 6 %), assembly 17 to 20 %, bookkeeping 23 to
  25 %, refining trials 7 %, the whole step-length search under 5 %. The three lines set
  before the run for a next same-result candidate (refining trials 8 %, set-up 10 %,
  bookkeeping 25 %) are not reached: none is taken up on my own. A test on the
  multigrid's residual is dropped (it would never trigger). The user's three open
  items on today's solver: symmetry about 3 % of a first-band step, threads about 4 %
  of a step and 2 % of a volume, the graphics card at best 10 to 15 % of a volume for
  another smoother, a library and a second code path.
- **A second brain on today's solver, B0032 raw (eadc27f, four workers): DONE 2026-11-29
  14:28 to 15:34** (`benchmarks/output/feasible_side_raw_full_b0032_eadc27f/`; reading written
  first). Certified; the same start; the first band 23.4 % closer than on 2026-11-20
  (4,810 against 6,278), its neighbour 5.4 %, every other band within 0.16 %; landmark
  median 0.2215 px against 0.2214; 3,826 s = 1.06 h. ONE CLAUSE NOT MET: two "multigrid
  set-up failed" lines in the first band at the third level, and that slab's level
  ended after 6 of 60 steps.
- **Why, and what limits the first band: DONE 2026-11-29 15:43 to 16:02**
  (`speed_probes/run_mgfail.sh`, `make_why.py`, `mgfail_probe.py`, `make_cut.py`,
  `run_cut.sh`; note, section 7). The failing level reproduces to the last digit. Cause:
  one to three simplices crushed to a slack of 1e-11 to 1e-12 carry second barrier
  weights of 1e18 to 1e20; the coarse matrices lose their digits, the dense factor
  fails or the multigrid's CG breaks down, the next step gains too little and the hold
  ends the level (ruling R94: the multigrid stays the default). Probe C: at every step
  of the first band a handful of simplices (1 to 90 of 1.4 to 3 million), under a strong
  pull and with room left, set the step length through the linear term of their
  volume; that is the method's damped regime and a matter for the user (note, 7b).
- **A floor on the slack in the second barrier weight: prototype, sweep, gate G11 part 1
  DONE 2026-11-29 16:08 to 16:39; Task 31 DONE 16:47; part 2 of the gate next.**
  `speed_probes/make_floor.py`, `run_floor.sh`, `run_floor_sweep.sh`, `run_gate11.sh`. The
  failing level with the floor at 1e-8: 60 steps, no failed set-up, L2 5,098.8 -> 4,382.4
  (today's default 5,070.6; `mg=0` 4,718.6); any value from 1e-10 to 1e-6 within 0.4 %,
  1e-5 worse, 1e-4 dead. Part 1: the sixteen artefacts and the 96-plane cut are the same
  files with the floor as without. A second switch (a weight from the pull on the
  simplex, the primal-dual scaling, inside the barrier's range) gains nothing and is
  dropped. **Task 31: commit d4d6b79** (BASE 292baee; brief `task-31-brief.md`; the
  option `s_floor`, OFF by default: `Mesh3.s_floor = 0.0`; in the record's settings and in
  the refusal of `resume=1`; 159 tests; task review clean, ruling R97 on its two minor
  points). The check after it: `speed_probes/after_floor.sh d4d6b79`. **Part 2 (reading
  in the ledger, 16:25): a full volume of each brain with `s_floor=1e-8`**
  (`run_gate11_volumes.sh d4d6b79` -> `benchmarks/output/feasible_side_raw_full_b0032_floor_d4d6b79/`
  and `..._b0039_floor_d4d6b79/`), B0032 against today's run on eadc27f, B0039 against V4.
  All met: a task that makes 1e-8 the 3D default (one line and its tests), then a
  whole-branch review.
- **Gate G11, part 2: READ 2026-11-29 19:31: B0032 meets every clause, B0039 does not; no
  task makes the floor the default (ruling R98).** B0032: no failed set-up, the first band
  13.3 % closer (4,810.3 -> 4,171.6), the other bands the same or closer. B0039: the first
  band 1.25 % FARTHER (8,878.6 -> 8,989.7; the clause allowed 0.5 %). The cause, reproduced
  to the last digit (`speed_probes/run_b39x.sh d4d6b79`): below the floor the crushed
  simplices are the weakest rows; the direction asks one of them for 20,900 times its
  slack, the step of the slab's large region is cut to it, and the hold ends the level
  after 5 steps (60 without the floor from the same field). The option `s_floor` stays in
  the branch, off; the brief drafted for the default was not used.
- **A second remedy, in a scratch copy only: hold the vertices of a simplex whose slack is
  below 1e-8 for the level (`speed_probes/make_freeze.py`, `run_freeze.sh d4d6b79`). READ
  21:35 on pieces: not built; its two volumes are measured for the user's decision
  (ruling R100).** It removes both failures (B0032's piece: 60 steps, no failed set-up,
  4,664.4 against 5,070.6 as it is; B0039's piece: 60 steps, 8,431.3 against 8,432.2) but
  is 6 % behind the floor on B0032's piece (4,382.4), which was its clause. Volumes:
  `run_freeze_volumes.sh d4d6b79` (ledger folder) ->
  `benchmarks/output/feasible_side_raw_full_<brain>_freeze_d4d6b79/`, reading in the ledger
  (21:35: the clauses of part 2 of G11). What becomes of the crushed simplices is the
  user's (note, 7b item 10).
- **The prototype of the wide form (note 7b item 9; the user: "Sure try after"): DONE
  2026-11-29 19:31 to 22:11, scratch copy only.** `speed_probes/make_wide.py`,
  `run_wide.sh d4d6b79`, `read_wide.py`, `run_wide_e2e.sh d4d6b79`. In the form first tried
  (a weight from the pull, inside the barrier's range too) it is rejected by its reading:
  the steps do not get longer and the later levels move by -3.7 to +4.6 %. With the
  simplices OUTSIDE the range only (theta 2), end to end on the first 49 planes of each
  brain (ruling R99): the first band 10.1 % (B0039) and 13.7 % (B0032) closer, the next
  band 8.2 % and 1.6 % closer, certified. By its rule it is worth a build. **Whether it is
  built: DECIDED by the user 2026-11-30 about 00:33, "Try it"** (an option that is off, a
  compiled scan of the simplices around the candidates; then a gate on the sixteen
  artefacts and a full volume of each brain; then the default, which stays theirs).
- **The two volumes with the vertices held: READ 2026-11-30 00:30: B0032 meets every clause
  (first band 4.8 % closer), B0039 does not (first band 8.2 % farther); closed.** By the
  reading neither remedy becomes a default. A piece shows why holding costs: a few dozen
  held vertices are an obstacle the neighbours run into, and the region's steps are 2 to
  5 times shorter (`speed_probes/run_floor10.sh d4d6b79`, arms C).
- **The floor at the low end of its flat range, `s_floor=1e-10` (ruling R101): pieces READ
  00:45, met; its two volumes READ 03:33: BOTH MEET EVERY CLAUSE** (B0039's first band
  0.46 % closer than V4, 8,878.6 -> 8,837.9, its fourth level at its 60 steps; B0032's
  12.5 % closer, 4,810.3 -> 4,210.8, no failed set-up; every band from z=48 on the same;
  the same landmark medians). On B0039's sensitive level it gives the number
  without a floor to six digits (8,432.247), where 1e-8 ended the level early; on
  B0032's failing level it does what 1e-8 does (the sweep of 2026-11-29). Volumes:
  `run_floor10_volumes.sh d4d6b79 1e-10` (ledger folder) ->
  `benchmarks/output/feasible_side_raw_full_<brain>_floor1e-10_d4d6b79/`, reading in the
  ledger (00:30: the clauses of part 2 of G11). All met: Task 33 makes 1e-10 the 3D
  default (one line and its tests; the sixteen artefacts and the cut keep their bits),
  then a whole-branch review.
- **Task 33: `Mesh3.s_floor = 1e-10` (the floor is on in 3D; 2D stays off). DONE
  2026-11-30 06:37: commit acd5810, review clean, 166 tests** (written 03:45, dispatched
  06:27 after the runs of gate G12, ruling R104: the gate needed the machine to itself;
  BASE a6ddcd8; report `task-33-report.md` and the review package
  `review-a6ddcd8..acd5810.diff` in the ledger folder; CRLF, ASCII, ruff and the suite
  checked by the controller). Brief `task-33-brief.md` (ledger folder): the one value, the
  module docstring's paragraph with the volumes' numbers, the usage line, six tests that
  name the old default (a record made with the old default or before the option is
  continued with `s_floor=0`, by the existing refusal). The check after it:
  `speed_probes/after_task33.sh COMMIT` -> `benchmarks/output/feasible_side_task33_<sha>/`
  (the sixteen artefacts and the cut against d4d6b79 without a floor, bit for bit; three
  fields on the NumPy path; with `wide=2`, sub20 and the cut against the wide arm of
  gate G12; a first-band piece against the commit before with `s_floor=1e-10`). Then
  whole-branch review 9 (eadc27f..HEAD: Tasks 31, 32, 33).
- **Task 32: the wide form of the Newton system as an option that is off (`wide=THETA`,
  `Mesh3.wide = 0.0`; ruling R102). DONE 2026-11-30 01:01: commit ea21acf, review clean,
  166 tests** (BASE d4d6b79; brief `task-32-brief.md`, report `task-32-report.md` and the
  review package `review-d4d6b79..ea21acf.diff` in the ledger folder; the commit as it is
  gives d4d6b79's sub20 bit for bit). On the compiled
  3D path only, as the multigrid: two compiled kernels (the gradient of the merit on the
  vertices that move; the scan of the cells around its non-zero vertices), `widen`,
  `_wide_of`; the simplices brought in join the system with their weight and no barrier
  force; `wide` in the settings of a record. The kernels were checked against plain NumPy
  in a scratch file first (`speed_probes/wide_kernels_check.py`).
- **Gate G12 (the wide form as built, theta 2; ledger 00:52).** Part 0, the check after the
  commit (`speed_probes/run_task32_check.sh COMMIT`): the commit as it is gives d4d6b79's
  sub20 bit for bit; two pieces without the option print the lines of the commit before;
  with `wide=2` they are within 0.5 % of the scratch copy's arms. Part 1, a quiet machine
  (`speed_probes/run_gate12.sh COMMIT 2 REF`): 16 of 16 and the cut certified; no artefact
  more than 1.0 % farther, their sum not larger, the cut within 0.2 %; Newton steps within
  10 %; time within 15 %. Part 2: a full volume of each brain (its reading is written when
  the floor's volumes are read). All met: put to the user as the 3D default.
  **Part 0 READ 01:05: all met** (the commit with the option off is the commit before; with
  `wide=2` it reproduces the scratch copy, one piece to the last digit, the other within
  0.14 %). **Part 2 WRITTEN 03:38** (ledger): a full volume of each brain on ea21acf with
  `wide=2 s_floor=1e-10` against tonight's volume with the floor alone: certified and the
  same start; no failed set-up; the first band at least 5 % closer; z[24,48) not more
  than 0.5 % farther; no band from z=48 on more than 0.2 % farther; landmark median not
  more than 0.005 px above, the first band's not more than 2 % above; the run not more
  than 15 % longer (read only if the starts took the same seconds within 3 %).
  **Parts 1 and 2 READ 06:27: NOT ALL MET, so `wide=2` STAYS AN OPTION THAT IS OFF** (one
  task: `run_gate12_volumes.sh ea21acf 2 1e-10
  benchmarks/output/feasible_side_gate11_d4d6b79/off/sub20.npy` ->
  `benchmarks/output/feasible_side_gate12_ea21acf/` and
  `benchmarks/output/feasible_side_raw_full_<brain>_wide2_floor1e-10_ea21acf/`; 03:49 to
  06:17). Part 2: both volumes certified, no failed set-up, landmarks unchanged, both
  runs 5 to 6 % shorter; B0032's first band 14.3 % closer (4,210.8 -> 3,609.9); B0039's
  1.6 % closer (8,837.9 -> 8,693.6; 5 % asked: NOT MET), 9 % closer after two levels and
  then its third level's slab z[0,24) ends after 23 Newton steps; one ordinary band of
  B0032 0.227 % farther (0.2 % allowed: NOT MET). Part 1: 16 of 16 and the cut certified,
  the base arm d4d6b79's files bit for bit, 6.1 % fewer steps, 5.3 % less time; sliver
  1.51 % farther and the sixteen together 0.14 % farther (NOT MET). The default is the
  user's either way; by the gate it stays off.
- **Probe W23 (ruling R105; reading in the ledger, 06:27): why that level ends at 23
  steps.** `speed_probes/run_w23.sh ea21acf` ->
  `benchmarks/output/feasible_side_edge_probe/w23_ea21acf/`: the first 73 raw planes of
  B0039 through two levels with the commit as it is (`wide=2 s_floor=1e-10`), then the
  slab z[0,24) at 0.002 with a reporting copy (`make_why.py`) in four arms: as the gate
  had it, with `hold=0`, without the wide form, with the floor at 1e-8. Untimed; nothing
  enters the branch from it; it ends with its reading and at most one more round of
  pieces. **READ 07:06: NOT REPRODUCED, which is the finding.** The cut follows the
  volume within 0.5 % through two levels; the gate's configuration then runs the third
  level's 60 steps and ends 9.0 % closer than the reference (8,242.6 against 9,060.4),
  never held (`hold=0` gives the same lines); the solver WITHOUT the wide form stalls at
  step 9 from the same field (one simplex under the floor crushed further at every step,
  the slab's step length cut to 1e-5, held); with the floor at 1e-8 the wide form also
  runs its 60 (8,204.1). So the volume's 23 steps are the stall (inferred: that level was
  a factor of 1,500 from retiring), and the stall is not the wide form's. The gate's
  verdict stands as written. Put to the user, not started: the record says which exit
  ended each slab level (a task of its own); the stall as the next study.
- **The check after Task 33 (`speed_probes/after_task33.sh acd5810`, 06:38 to 06:46): ALL
  AS REQUIRED** (the sixteen and the cut bit for bit with the same counters; three fields
  on the NumPy path; with `wide=2` sub20 and the cut are the gate's wide arm; the piece
  prints ea21acf's line with `s_floor=1e-10`, and with `s_floor=0` the line without a
  floor).
- **Whole-branch review 9 (opus; eadc27f..acd5810 = Tasks 31, 32, 33; requirements
  `final9-requirements.md`, package `review-final9-eadc27f..acd5810.diff`): READY TO RELY
  ON, 06:47; nothing critical or important.** Its fix wave (ruling R106; brief
  `final9-fix-brief.md`, report `final9-fix-report.md`): **DONE 07:03, commit a206f7b,
  re-review clean, 166 tests**: a floor at or above `s_hat`, or a nan, is refused; the
  first log line of a level names the simplices the wide form brought in; two tests
  tightened (the merit keeps the true slack; the wide form's rows are the scan's). Left
  by ruling: the scan's transient memory at full width; recording which exit ended a
  level. The check on real data on a206f7b
  (`benchmarks/output/feasible_side_task33_a206f7b/`, 07:05 to 07:12): ALL AS REQUIRED,
  the same arrays, counters and piece lines as on acd5810.
- **Open with the user after this (2026-11-30 07:13):** the default of the wide form (off
  by the gate; the option exists); a task that records which exit ended each slab level
  (no number changes); the stall of a crushed simplex as the next study on the first band
  (a scratch copy, its rule first). **ANSWERED 2026-11-30 about 15:45: "Sure leave it off.
  2. yes. 3. go / what are left?"** The wide form stays an option that is off (decided);
  the record task is Task 34; the stall study is started (below).
- **Task 34: the statistics and the record of a level say how it ended. DONE 2026-11-30
  16:34: commit ce90321, review clean, 169 tests, and the check on real data all as
  required** (the sixteen and the cut are a206f7b's arrays with the same counters; the
  stall of probe W23 now prints "ended after 9 Newton steps: nothing moves, 481538
  vertices held, smallest slack 7.7e-14"; the implementer's commit 62129d4 had its
  co-author line corrected by an amend, the same tree; three minor points of the task
  review left by ruling R108). First reading of the records: 4 of the 64 levels of the
  sixteen end with `no step` after 5 to 7 steps, one at the cap. BASE 65f71fa;
  brief `task-34-brief.md`, report `task-34-report.md`, review package
  `review-65f71fa..ce90321.diff` (ledger folder). The Newton loop of a level names its exit
  (`cap`, `budget`, `retired`, `nothing moves`, `no length`, `no step`); the statistics
  handed to `on_level` at the end of a level carry `exit`, `held` (vertices the hold took
  out during the level) and `smin` (the smallest slack at its end; ruling R107); the slab
  driver gives one entry per slab solve under `slabs` (`z`, `newton`, `exit`, `held`,
  `smin`) and ends the log line of a slab with the exit; `fsp_local` logs one line at the
  end of a level. `main`, `_saved_run` and `_solve_slab` do not change, nothing reads the
  new keys, a record without them is continued as before. The change and its tests were
  run in a scratch copy on both paths before the brief. The check after it:
  `speed_probes/after_task34.sh COMMIT` -> `benchmarks/output/feasible_side_task34_<sha>/`
  (the sixteen artefacts and the cut against a206f7b's arrays and counters, three fields on
  the NumPy path, with `wide=2` sub20 and the cut, piece A, the stall of probe W23 with the
  solver's own line, and what the records say; reader `speed_probes/read_exits.py`).
- **The stall study (the user: "3. go"; scratch copies only, each run behind a reading
  written first; nothing enters the branch before a gate).** Probe S1, the diagnosis
  (`speed_probes/make_stall.py`, `run_s1.sh a206f7b` ->
  `benchmarks/output/feasible_side_edge_probe/s1_a206f7b/`; reading in the ledger, 16:26):
  on the state in which probe W23 found the stall, a reporting copy says for the five
  simplices nearest the wall what the full step does to their volume (linear, quadratic,
  cubic; the linear term again with four times the multigrid iterations), their weight in
  the matrix against the true one and how tight the simplices around them are; five arms
  (the solver as it is, `hold=0`, the true weight with the multigrid and with the diagonal
  CG, the floor at 1e-8). What follows is decided in the reading: a linear loss -> the
  candidate that the direction may not compress a simplex under the floor; a quadratic
  loss -> a local step that lets a crushed simplex back out; either with its own rule
  before its first run; at most one candidate goes to a gate on volumes.
  **S1 READ 16:53: the loss is linear and it is the solve's error** (four times the
  multigrid iterations change its sign at four of eight steps; about 1e-7 of volume at
  the full step on the stiff row; under a floor the simplex settles at about floor^2 /
  1e-7), and **the hold ends the level on one weak step** (without it the region
  recovers at the next step). **S2 READ 16:53** (`make_settled.py`, `run_s2.sh ce90321`,
  `read_s2.py`): the four `no step` levels of the sixteen come from a settled vertex that
  is an unknown without the forces of its wholly settled simplices; one line cures them,
  12 of 16 arrays keep their bits, the rest end 2e-7 to 9e-7 closer; a gate of its own,
  the user's to allow, not started. **The first candidate on pieces READ 17:15**
  (`make_tangent.py`, `run_k3.sh ce90321` -> `k3_ce90321/`; reading 16:41): the direction
  may not compress a simplex under the floor; the stall of W23 is cured (8,175.4 against
  9,127.9 held; the true weight 8,166.4; the floor at 1e-8 alone 8,090.8), nothing
  changes where no slack is under the floor; NOT PASSED by its clauses (at the default
  floor 1.05 % behind the floor at 1e-8 on W; at 1e-8 held on B at step 8). **S3 READ
  17:18** (`run_s3.sh a206f7b`): on B the step that leads to the hold is cut by a
  simplex just above the floor (solve error of 1.5e-4 in a cell of stiff rows), and at
  that level a normal step gains only 1.9 to 11 times the hold's limit. **The second
  candidate on pieces RUNNING since 17:21** (`make_hold2.py`, `run_k4.sh ce90321` ->
  `k4_ce90321/`; reading 17:20): a region is held only when it is weak at two steps in
  a row, alone and beside the first candidate; clauses L0 to L4 (the pieces, and the
  sixteen and the cut within 0.5 % a field, 0.05 % in their sum and 3 % in steps).
  **READ 17:42: NOT PASSED** (the pieces as hoped; the sixteen take 943 Newton steps
  against 906, +4.1 %, and the cut 325 against 312: one small region creeps). The same
  runs show that every compression measured is the solve's error, and that the first
  candidate's correction disturbs the neighbours in a crowded cell. **The third
  candidate (ruling R109), on pieces READ 18:05: MEETS EVERY CLAUSE at the default
  floor** (`make_polish.py`, `run_k5.sh ce90321` -> `k5_ce90321/`; reading 17:42; clauses
  M0 to M4): after the linear solve the direction is corrected in the span of the volume
  gradients of the active simplices under 1e-6, (Z H Z^T) y = Z r, d += Z^T y; W 8,092.5
  (the commit held at 9,127.9; the first candidate 8,175.4), A 4,395.9 (+0.27 %), B
  8,429.6 (-0.03 %), B with the floor at 1e-8 carried through (8,422.0), the sixteen in
  the same 906 steps with 14 arrays unchanged, the cut 0.005 % closer in the same 312.
  **Its two volumes, 18:07 to 20:44** (`run_polish_volumes.sh ce90321 1e-6`,
  `run_field_full_polish.sh` in the ledger folder ->
  `benchmarks/output/feasible_side_raw_full_<brain>_polish_ce90321/`; reading in the
  ledger, 18:05: certified with the reference's start; no failed set-up; no slab solve
  of the first 48 planes ended by the hold; the first band and z[24,48) not more than
  1.0 % farther than last night's volumes with the floor alone; no later band more than
  0.05 % farther; landmarks; Newton steps not more than 3 % more). All met on both: a
  reviewed task builds it into the branch, on in 3D; else it is put to the user as
  measured. **READ 20:50: seven of the eight clauses met on both brains** (first band
  B0032 0.87 % closer, B0039 0.20 % farther; z[24,48) +0.09 % and -0.49 %; no later band
  more than 0.010 % farther; landmark medians +0.00004 px; 2,916 / 2,913 and 2,785 /
  2,783 Newton steps; both certified; the time not readable, the machine was shared).
  **The clause on the hold is met on B0039 and open on one slab solve of B0032:** the
  eight slab solves inside the first 48 planes all run their 60 steps, but the slab
  z[36,60), half inside, ends its last level after 13 steps with 39,838 vertices held
  (the reference: 9 steps, its ending not recorded), and the clause does not say whether
  that slab counts. Ruling R110: not settled by my own reading; **a control RUNNING
  since 20:50** (the commit without the correction on the whole of B0032,
  `run_field_full.sh raw_full_b0032_control_ce90321`; its reading in the ledger, 20:50):
  the control ends that solve before its cap with more than 10,000 held -> the clause is
  met and Task 35 is dispatched; else the candidate is put to the user as measured and
  not built. **THE CONTROL READ 22:18 (it ran 20:56 to 22:14): its final array is last
  night's reference bit for bit (the same sha256), and it ends that solve after 9 steps
  with 52,445 vertices held (with the correction: 13 steps, 39,838 held, 0.006 %
  closer). THE CLAUSE IS MET, ALL EIGHT ARE MET ON BOTH BRAINS, THE GATE IS PASSED.**
  On B0032 the eight slab solves inside the first 48 planes run their 60 steps in the
  control as well: the first band's 0.87 % there is full-length levels with better
  steps, not a stall taken away. Still to do: the correction's own time on a piece (the
  control took 4,619 s for the arrays of last night's 4,005 s: the machine, not the
  code).
- **Task 35: the linear solve of a Newton step is completed on the simplices near the
  wall (option `near`, 1e-6 on the compiled 3D path with three unknowns a vertex; off
  in 2D, with `inplane` and on the NumPy path; `near=0` gives the commit's arrays).
  DONE 2026-11-30 23:46: commits 4c8c4e4, 8d24df1 and 5527bd7 (branch code HEAD), the
  reviews clean, 173 tests, the check on real data all as required, no cost in time that
  can be measured** (what happened is at the end of this bullet; it was dispatched 22:20
  after the gate: brief `task-35-brief.md` in the ledger folder,
  written and run in a scratch copy before the gate: the draft at its default is the
  prototype's arrays bit for bit on the sixteen and the cut, `near=0` the commit's;
  BASE = the docs snapshot made just before the dispatch). `NEAR_ROWS = 500`, `Mesh3.near`,
  `complete_near_wall` (the Galerkin correction after `solve_slots`), `_near_of`
  (validation in the pattern of `_wide_of`), the option through `fsp_local`,
  `fsp_slabs`, `main` and `_saved_run` (a saved run made with another `near` is
  refused), the module docstring's paragraph with the volumes' numbers; four new tests
  and six adjusted (169 -> 173). After it: the check on real data (`near=0` = ce90321's
  arrays; the default = the prototype's arrays and the three pieces' lines), the
  correction's own time on a piece, whole-branch review 10 (Tasks 34 and 35), and the
  user is told that it is on in 3D and how to turn it off.
  **What happened.** The implementer's commit 4c8c4e4 had one failing test, MINE: it
  compared a pooled run with a run in the calling process bit for bit with `near=0.03`,
  and they agree only when the caller's BLAS is on one thread (my scratch run had the
  thread variables at 1; the dense system is LAPACK's). Ruling R111: the numerical code
  stays; the test compares two pools, as the multigrid's does, and the docstring names
  the proviso the driver already documents (amendment `task-35-fix1.md`, commit 8d24df1).
  Task review (sonnet): compliant, nothing critical or important, three minor points left
  by ruling R112. **The timing** (`speed_probes/time_near.sh 8d24df1`, piece A, four arms
  one at a time): `near=0` 261.5 and 262.7 s, the default 258.5 and 261.8 s: no cost that
  can be measured. **The check on real data** (`speed_probes/after_task35.sh`, on 8d24df1
  and again on 5527bd7 -> `benchmarks/output/feasible_side_task35_<sha>/`): `near=0` is
  ce90321 bit for bit with the same counters (the sixteen, the cut, the wide form, the
  NumPy path); the default is the prototype bit for bit (the sixteen, the cut, the pieces
  W 8,092.549, A 4,395.894, B 8,429.634); W with `near=0` is the stall.
- **Whole-branch review 10 (opus; Tasks 34 and 35; a206f7b..8d24df1; requirements
  `final10-requirements.md`). DONE 2026-11-30 23:46: nothing critical or important.** It
  confirmed the algebra on the solve's own matrix and right-hand side, finiteness, that a
  singular system gives one correction whatever solution is taken, the descent property,
  the cap, the plumbing and Task 34's exits, and it showed that my explanation of the
  thread difference (a rank cut of `lstsq`) was wrong: the system has full rank and the
  difference is rounding of a threaded BLAS amplified by the solver's discrete
  decisions. Four minor findings, all in ONE fix wave (commit 5527bd7; brief
  `final10-fix-brief.md`, run in a scratch copy first; rulings R113 and R114): a dense
  solve on which LAPACK gives up keeps the direction as solved and says so on stderr;
  ties of the cap go to the lower index; the test of the correction checks that the call
  hands over the system of the solve; a comment. One scoped re-review: all addressed,
  nothing new broken. The check on real data on 5527bd7: no result changes.
- **Open with the user after this (2026-11-30 23:47):** that `near` is on in 3D (the
  process put it there; `near=0` or one value turns it off); the one-line correction for
  a settled vertex (note 7b, item 11; changes the bits of 4 of the sixteen; needs a gate;
  not started); and, still open by their word, the graphics card, symmetry, threads, and
  a lower step cap.
- **The robustness check (2026-12-01; the user: "check and make sure what you have done is
  robust and not a heuristic fix").** Three checks, readings in the ledger at 08:25:35:
  an independent audit (opus; `audit-brief.md`, `audit-report.md`), the sensitivity of
  `near` (met: it does not hang on its numbers), and the four unseen brains as full
  volumes on 5527bd7 (ruling R115; B0049 met every clause; B0053 running; B0200 and B0213
  moved to the corrected code by ruling R120). Results in the note, section 7, "The
  robustness check the user asked for".
- **Task 36, the two defects of logic the audit named. DONE 2026-12-01 09:58** on the
  user's word ("Investigate the over engineering and fix defects"): commit ccb76e6 on
  04b873b; R2 a settled vertex is not an unknown (both branches; `_wide_grad` follows),
  R1a a direction that is not finite stops its own vertices only, R1b a region at length 0
  leaves the step-length loop; 177 tests (four new); task review clean (five minor points
  left, ruling R121). Gate G13 (ledger, 09:27:44): P0 to P2 met on the commit's own bytes
  (the sixteen: 12 arrays bit for bit, the others 0.00000 to 0.00009 % closer, every `no
  step` gone; the cut 0.003 % closer). **Still to read: P3 (the pieces W, A, B), P4 (the
  twelve 2D rows, `speed_probes/p4_2d.py`), P5 (two unseen volumes, the commit before
  against the commit).** If P5 is not met the task is undone by a commit and studied.
- **Study F, what each mechanism buys in the first band (2026-12-01; the user: the first 24
  planes are to be "as close as possible within reason").** The first 49 planes of B0039
  and B0032, all four levels, the code of ccb76e6 (`speed_probes/run_studyF.sh`,
  `read_studyF.py`); arms F0 default, F1 `wide=2`, F2 `max_newton=120`, F4 `s_floor=0`,
  F5 `near=0`, then F3 and F6 if needed; reading in the ledger at 09:40:47 (nothing under
  1 % is an effect; the wide form earns a recommendation at 5 % closer on both brains,
  then two volumes, and its default stays the user's; the floor and `near` each have to
  show a failed set-up, an early end or 3 % without them, else their removal is put to
  the user). Batch 1 (F0, F1) is queued behind the volume of B0053 and a quiet machine
  (`speed_probes/run_after_b0053.sh`).
- **After that, in this order:** the readings of P3 and P4; study F's batches 2 and 3; the
  volumes on ccb76e6 (B0049 and B0053 for P5, then B0200 and B0213, whose two placeholder
  folders are removed first); a whole-branch review (opus) of Task 36 and whatever study F
  leads to; the note and the plan committed to the branch.
- **The night of 2026-12-01 to 12-02. DONE 06:03** (the user: "Plan to run this overnight";
  ruling R123: 22:00 to 07:00): Task 36's P5 met (its gate is complete); B0200 and B0213 on
  ccb76e6 meet every clause (four unseen brains of four); the wide form's two full volumes
  meet V1 to V5 (the first band 9.5 % and 12.9 % closer); study F: the floor has no effect
  beside `near`, `near` is needed, and the step budget is the first band's large lever
  (120 steps: 34 to 44 % closer; wide + 120: 41 to 49 %; wide + 240 on B0039: 57 %, the
  landmark median halved). Ruling R124 added F7 (wide + 240) to the night; ruling R125
  defers whole-branch review 11 to the tasks that follow the user's answers.
- **Open with the user (2026-12-02 06:05; ANSWERED the same day, see the next lines):**
  (a) the wide form as the 3D default
  (recommended); (b) the floor removed (recommended; two volumes first); (c) the step
  budget (60 today; 120 or 240 measured on cuts); (d) a night of full volumes with nothing
  beside them to measure what (c) costs in time (B0039 and B0032, the candidate default
  against today's). Then one task for what they decide, its gate written first, and
  whole-branch review 11 over it and Task 36.
- **The user's steer (2026-12-02, about 10:50): "when i say optimizations for speed, etc.,
  i want general, not tuned heuristic. stuff like vectorization, etc."** Rulings R128 and
  R129: (a) the wide form stays an option that is off; (c) the step budget's default
  stays 60; (b) the floor's removal goes on (it takes a tuned patch out). Speed tasks
  from here on give the arrays and the counters of the commit before them bit for bit
  and are kept only on a gain shown by a clean night timing. Heavy runs only at night
  (the user works on this machine in the day): a launcher that waits for 22:00 and a
  quiet machine and starts nothing new after 07:00.
- **Task 38, the bookkeeping of a Newton step, the same results bit for bit. DONE
  2026-12-02 11:39** (commit 931be64 on f4b8adf; `task-38-brief.md`,
  `task-38-report.md`, `review-f4b8adf..931be64.diff`): the settled flags, the vertices
  off the input, the index map, the low-slack set (`low_after`), the system's vertices
  and the touching cells are kept up to date in place of rescans and `np.unique`; the
  regions come from a compiled union-find with SciPy's numbering (`_uf_labels`). 184
  tests (four new); task review clean, four minor points parked for review 11 (ruling
  R130). Gate G14 (ledger, 10:53:18): S0 and S1 met (arrays and counters bit for bit
  against ccb76e6: the sixteen and the cut in two settings, the twelve 2D rows, the
  NumPy path, `inplane=1`, `start=multiscale`, `slab=6`;
  `speed_probes/after_task38.sh`). **S2 and S3 read 2026-12-03: MET, THE TASK IS KEPT**
  (a step 16.6 % cheaper on piece A and 16.5 % on an ordinary slab piece, where 8 % on one
  was asked; every array bit for bit; B0213 as a full volume: the array of ccb76e6 bit
  for bit, 3,395 s against 4,007 s of the night before).
- **Two light checks on other kinds of field. DONE 2026-12-02 12:59** (ledger 13:01:57;
  `speed_probes/general_checks.sh`, `general_2d.py`): four elastix boxes and the 40
  folded small 2D cases, all certified in every arm; a field whose levels end before the
  cap keeps its bits with a larger step budget, a field at the cap ends closer (2D: 5 to
  76 % with 240 steps a level, at 2.9 times the set's seconds). No default follows.
- **Task 39, the solves of a colour are handed to the pool longest first, the same
  results bit for bit. DONE 2026-12-02 13:37** (commit 3466a94 on 8347446;
  `task-39-brief.md`, `task-39-report.md`, `review-8347446..3466a94.diff`; ruling R131):
  found by a replay of five volume logs (`speed_probes/order_model.py`): in the planes'
  order a colour often ends with one long solve and idle workers, 11 to 14 % of the
  levels' wall of the three ordinary brains and 1 to 5 % on B0039 and B0032. The rule: the
  longest solve of the level before on the slab's planes first; at the first level of a
  run the most vertices off the input first (`_longest_first`, `collected(tasks, order)`).
  187 tests (three new); task review clean, one minor point parked for review 11 (ruling
  R132). Gate G15 (ledger, 13:16:29): O0 and O1 met (with a real pool sub20, subslab and
  the cut give the arrays and counters of 931be64; `speed_probes/after_task39.sh`).
  **O2 and O3 read 2026-12-03: MET, THE TASK IS KEPT** (B0213 as a full volume on 3466a94
  straight after S3: the array of ccb76e6 bit for bit; levels 2,905 s against 3,156 s,
  7.95 % shorter, where 5 % was asked and the replay had said 13.6 %: the same 90 solves
  cost 6.9 % more in sum once the pool is kept busier. O3, the replay on T1's logs with
  that ratio: about nothing on B0039, 2 to 4 % on B0032). On B0039 as a full volume
  (reading H1, the morning of 12-03) the newest code gives the volume of ccb76e6 bit for
  bit, and its first level, the one part with a quiet machine in both runs, takes 1,261 s
  against 1,508 s.
- **The night of 2026-12-02 to 12-03, queued as one chain** (task bby3n6gvh,
  `speed_probes/run_night3.sh "2026-12-02 22:00" "2026-12-03 07:00" ccb76e6 931be64 3466a94 ... 7200 "demons_1"`;
  readings in the ledger at 10:47:01, 10:53:18, 11:12:13 and 13:16:29; the chain of 11:39,
  task bqwi1evlc, was stopped before it started anything): timed, one run at a time: T1
  (B0039 and B0032 with `s_floor=0` on ccb76e6 against the volumes of polish_ce90321),
  G14's S2 and S3, G15's O2 (B0213 on 3466a94), the clock of a step on 3466a94
  (`speed_probes/run_clock3.sh`); not timed: the curve of the first level at the defaults
  to 960 steps on both 49-plane cuts, and the whole demons_1 field (G-C). **The whole
  elastix_0.1 field (G-C) is for the next night, its reading unchanged.**
  **RUN AND READ 2026-12-03** (22:00:10 to 04:38:28, every section, exit 0; ledger
  04:46:05 and 04:50:45; the note, section 7, "The night of 2026-12-02 to 12-03"): both
  speed tasks kept (above); the demons field certified and close at the defaults (0.31 %
  of the voxels moved more than 0.5 px, all four levels in 4,143 s); the curves end
  themselves after 374 and 464 steps, 3.0 and 3.9 times closer than at 60; the clock of
  a step has no bookkeeping part above 7 %. T1: B0032 met every clause; B0039 missed one
  (the last level of z[0,12) ends after 39 steps with 248,688 vertices held where the
  reference's ran 60), and the reference turned out to be the wrong one for it (made
  before Task 36; the cut on ccb76e6 ends the same solve early with the floor on). The
  two T1 walls are not used (another program's load beside both).
- **The morning of 2026-12-03, two volumes of B0039, each alone** (task bli0zmpl8,
  `speed_probes/run_morning_1203.sh`; readings T1b and H1 in the ledger at 04:46:05,
  written before the runs; ruling R133): the control on ccb76e6 at the plain default,
  then the newest code. **T1b: EVERY CLAUSE MET** (with the floor on or off all 90 slab
  lines are the same; the fields differ in 24 planes by at most 0.0041 px), so the floor
  is removed. **H1: the volume of 3466a94 is the volume of ccb76e6 bit for bit**; its
  walls are a pair only up to 06:27, when another program's load came on.
- **Task 37, the floor on the slack removed. DONE 2026-12-03 07:28** (commit 7f9f6ef on
  62602b7; `task-37-brief.md`, `task-37-report.md`, `review-62602b7..7f9f6ef.diff`; the
  user's "sure" of about 06:32). The second barrier weight takes the slack itself, as
  `s_floor=0` did; the parameter, its plumbing and its record key are gone; the command
  line refuses EVERY option name it does not read (`OPTIONS`) and the slab driver every
  keyword it cannot hand on, before anything runs (until now an unknown option was
  ignored without a word). 188 tests; task review clean (two minor points, ruling R134).
  Gate G16 (ledger, 05:53:54, written before any of its code): R0 met; R1 without the
  pieces met (`speed_probes/after_task37.sh 7f9f6ef ... nopieces`: the sixteen and the
  cut at the defaults and with `wide=2 max_newton=240`, the twelve 2D rows, six pairs
  against 3466a94 with `s_floor=0`: the same arrays and counters everywhere). **The
  pieces and R2 read 2026-12-04: MET, THE GATE IS COMPLETE** (B0039 and B0032 as full
  volumes with da7605c give the `s_floor=0` arrays of ccb76e6 bit for bit; the pieces A,
  W and B give the arrays of 3466a94 with `s_floor=0`, piece B with a smallest slack of
  4.4e-11, under the old floor).
- **Whole-branch review 11 (opus; 5527bd7..7f9f6ef = Tasks 36, 38, 39, 37). DONE
  2026-12-03** (`final11-requirements.md`, `final11-code-5527bd7..7f9f6ef.diff`): ready to
  rely on, with fixes; nothing critical; one important finding (Task 37 refused a record
  made with a floor without saying what to do) and six minor ones; its answer to the
  named question on B0039's early end: no defect in what the freeze rule reads. Triage:
  rulings R135 and R136. **Its one fix wave: commit 7a54d5c** (`final11-fix-brief.md`,
  `final11-fix-report.md`): a record made with a floor is CONTINUED with a notice; the
  slab driver's keywords are an explicit list (`SLAB_KW`); the start alone builds no step
  state (0.8 GB and a scan of every simplex less at every volume's start); path halving
  in the last scan of the union-find; `touching` takes any empty array; docstrings. Its
  scoped re-review: all nine addressed, and one regression of the wave itself (`if mus:`
  fails for an array of levels), corrected in round 2: **commit da7605c = BRANCH CODE
  HEAD** (190 tests; re-reviewed; ruling R137). G16's R1 without the pieces was run again
  on both fix commits: the same arrays and counters everywhere
  (`benchmarks/output/feasible_side_task37_7a54d5c/` and `..._da7605c/`).
- **The night of 2026-12-03 to 12-04, one chain** (task b1k3supfv,
  `speed_probes/run_night4.sh "2026-12-03 22:00" "2026-12-04 07:00" da7605c 3466a94 ...`;
  every section waited first for a total CPU below 20 %; readings in the ledger at
  2026-12-03 05:00:31, 05:53:54 and 07:09:09 and 2026-12-02 10:47:01). **RUN AND READ
  2026-12-04** (22:00:21 to 04:12:03, every section, exit 0; ledger 04:17:33 to
  04:33:43; the note, section 7, "The night of 2026-12-03 to 12-04"):
  - G16 complete (above). B0039 with da7605c: 2,934 s against 3,546 s on ccb76e6, both
    alone: 17.3 % off the whole, 17.9 % off the levels, the same bits. B0032: 3,440 s.
  - W3: B0213 with three workers gives the four-worker array bit for bit, its levels 5.0 %
    longer (3,049 against 2,905 s). A replay of the slab lines: with four workers all four
    are solving for 80 to 90 % of a volume's levels.
  - K1 and K3 (run again at 04:20, `speed_probes/run_company2.sh`, because the chain's
    ladder ran beside another program's load; ruling R138): four copies cost 1.77 times
    a step of one (1.15 -> 2.04 s), so MORE WORKERS ARE NOT A SPEED OPTION; a fast core
    each takes 4.0 % off four copies, where 8 % was asked: PLACEMENT IS DROPPED. K2: with
    three solves beside it every part of a step grows (1.85 times), the multigrid's
    iterations most (2.21 times, 32 % of a step there).
  - TH: threads for the curvature blocks and the volumes give the same bits; a step is
    7.7 % cheaper alone and not cheaper beside three solves, where 6 % was asked in
    both: THREADS ARE DROPPED, nothing is built.
  - G-C: the whole elastix_0.1 field at the defaults is certified and far (L2 54,340
    after the start, 27,358 when the 7,200 s ended inside the fourth level; 83.3 % of the
    voxels more than 0.5 px away, the rule of T3 asks at most 11.1 %). G-C2, written and
    run the same night (`speed_probes/run_field_ms.sh`, ledger 04:21:09 and 06:38:21):
    the same field with `start=multiscale` ends at L2 2,661 with 11.27 % moved, 0 folds,
    in the same 7,200 s (its start 1,374 s); the default start is not changed (the
    user's decision of 2026-11-24).
  - Read from the system: the machine's memory is a kit sold for 3200 MHz configured at
    2133 MHz (two modules of 32 GB, CMK64GX4M2E3200C16; a Dell Inspiron 3020).
- **The user's "Investigate B-E" (2026-12-04, shortly before 10:38), after six options
  for speed were put to them** (A the machine's memory at its rated speed, B the inner
  solver in single precision, C half of the symmetric matrix, D the graphics card, E the
  start and the reports on idle cores, F fewer stages). B to E are SCRATCH prototypes in
  a hooked copy of the solver (`speed_probes/make_hooked.sh`, `add_hooks.py`,
  `speed_probes/hooks/hook_solve.py` (B, C; mine), `hook_colour.py` with
  `gpu_cycle_probe.py` and `gpu_solve_probe.py` (D) and `hook_start.py` with
  `start_only_e.py` and `report_clock_e.py` (E), the last two by subagents on sonnet:
  `probe-D-brief.md`, `probe-D-report.md`, `probe-E-brief.md`, `probe-E-report.md`).
  Nothing is built into the branch. Readings in the ledger: 11:00:49 (B, C), 11:21:03
  (D, E). **Queued for the night of 12-04, one chain** (task bnh0dfbpb,
  `speed_probes/run_night6.sh "2026-12-04 22:00" "2026-12-05 05:45" da7605c ccb76e6
  "f32fbsym2 sym2 f32fb" "B0049 B0053 B0200"`): B and C on slab pieces
  (`run_solve_probe.sh`), D (`run_card_probe.sh`), E (`run_start_probe.sh`), then full
  volumes: B0213 as it is, B0213 and B0039 with the variants that pass their quality
  gate (`run_field_hooked.sh`), and cohort volumes while there is time.
  **As it went (2026-12-05):** the chain started nothing. It waits for a quiet machine,
  and other sessions on this PC ran another project's test suites through the night
  (seen at 03:04, when the user asked "how is it"; ledger 03:11:16 and 03:42:43, rulings
  R139 and R140). A second launch with the wait's memory matched to each section
  (`run_night7.sh`) was stopped as well. Only the half that is not a clock ran
  (`speed_probes/run_quality_only.sh da7605c "2026-12-05 06:45"` ->
  `benchmarks/output/feasible_side_edge_probe/quality_da7605c/`, 03:43 to 04:56; ledger
  04:59:26; the note, section 7, "The night of 2026-12-04 to 12-05"): `f32fb`, `sym1`,
  `sym2` and `f32fbsym2` pass their quality gate; single precision goes back to double
  on every first-band piece; the half-stored matrix takes another path there; the sweep
  order the card needs is a weaker solve there. **Owed, on a machine that is left
  alone:** the clocks of B, C and D on pieces (from clock-only versions of
  `run_solve_probe.sh` and `run_card_probe.sh` that read `quality_da7605c/` for the gate
  and the card's dumps: to be written), E on a full volume (`run_start_probe.sh`), the
  volumes with `f32fbsym2`, `sym2` and `f32fb`; after them the readings C1 and C3 below.
  The user is asked when the machine can be had (their other sessions paused for a
  window, or their word that the two may share it).
  **As it went (2026-12-06):** the user answered "Sure" at about 01:13; a minute later
  another session started the other project's test suite, so the night ran as a QUEUE
  (`speed_probes/run_queue.sh` + `speed_probes/night8_items.sh`; queue file
  `benchmarks/output/feasible_side_edge_probe/night8_queue.txt`; rulings R141 to R146,
  ledger 2026-12-06 01:30:41 to 06:10:55; the note, section 7, "The night of
  2026-12-06"): a timed run starts only in a quiet moment, is watched, and is made
  again if it was disturbed; a full volume's clock counts only with a clean load log.
  The machine was quiet from 02:58 to 05:38: all 34 timed runs of B, C, D and E on
  their first try, then the volume B0213 with `f32fb` (quiet throughout) and the plain
  volume again (clean for its start and first level). RESULT BY THE RULES WRITTEN
  BEFOREHAND: B, C and D are not recommended; E is worth about 2 % of a volume (the
  exact shortcut for the report recommended as a small saving, threads for the start
  two points under their line). The queue was stopped at 06:09 when the suites were
  back; NOT RUN and left in the queue file: B0213 and B0039 with `f32fbsym2`, B0213
  with `sym2` (they cannot change the recommendation; `run_queue.sh` goes on where it
  stopped). Nothing is built into the branch.
  **Decided (2026-12-06, about 10:02):** the user's answer to the three calls (stop B, C
  and D? build the report's shortcut? run the three volumes?) was "Do what is best".
  Ruling R147: what was recommended is done. B, C and D stop; the three volumes are not
  run (their lines are commented out in `night8_queue.txt`); the shortcut is Task 40.
- **Task 40, a report does not count the best-diagonal floor on a field that is above
  the threshold, the same reports. DONE 2026-12-07 07:48** (commit 06496dd on e060681;
  `task-40-brief.md`, `task-40-report.md`, `review-e060681..06496dd.diff`; rulings R147
  and R148): `census()` in `fsp_probe.py` takes the smallest cell volume once and skips
  `n_neg_best_diagonal` when it is above `THR + FLOOR_GUARD` (0.01 + 1e-6): the fixed
  decomposition is the first of the four diagonals, so the count is then 0. The guard
  separates the rounding between the two compiled kernels (measured: at most 5.3e-13 on
  a finished volume) from the distance of a certified field from the threshold (1e-4).
  192 tests (two new); `ruff check` and `ruff format --check` pass; task review:
  compliant, approved, nothing critical or important; its two "cannot verify from the
  diff" items resolved by the controller (the package's diagonal tables; the minimum of
  every finished volume). Check on real data (`speed_probes/after_task40.sh 06496dd
  e060681 full` -> `benchmarks/output/feasible_side_task40_06496dd/`): with a real pool
  sub20, subslab and the cut give the arrays, the records and the report lines of the
  commit before; `census()` of both codes returns the same dict on a folded field,
  inside the guard, on a certified piece and on a full start field. Worth about 6 to
  7 s a report, half a minute of a volume (1 %). No whole-branch review for this one
  change (R148). BRANCH CODE HEAD = 06496dd.
- **Queued for the night of 2026-12-04, one chain, REPLACED the same day by the chain
  above (stopped asleep at 11:31; its readings C1 and C3 move to a later night)** (task
  btide5ur1,
  `speed_probes/run_night5.sh "2026-12-04 22:00" "2026-12-05 05:30" "2026-12-05 07:00"
  da7605c ccb76e6 "B0213 B0049 B0053 B0200" 16200 "start=multiscale"`; readings C1 and
  C3 in the ledger, 2026-12-04 06:38:21): B0213, B0049, B0053 and B0200 as full volumes
  with da7605c, each alone (the cohort's table on one code; each array against its
  array of ccb76e6), then raw B0304 with `start=multiscale`, three workers and a
  budget that ends before 07:00 (certified is required; no rule on closeness).
- **From here:** NO SPEED TASK IS STARTED. Every same-result candidate that was open is
  measured and none passes its line (the note, 7b item 14). What is left with the same
  bits is the part one process does alone (the start and the driver's reports, 9.4 to
  11.0 % of a volume; a realistic half is 5 %). The user's calls: stop the speed work
  here; the options that change rounding (a single-precision V cycle, the matrix's
  symmetry); the graphics card; the machine's memory. Not recommended and dropped by
  measurement: more than four workers, a schedule across colours, placement, threads.
  Parked: a trace of why the freeze rule takes B0039's large region at step 31 on the
  new state (a log line at every hold of a large region and a run from the state after
  the third level); the whole elastix_0.03 field. At the
  plan's end: the rulings R1 to R155 are in the ledger, each with what it costs if
  wrong, and the choice of merge, pull request or keep is the user's.
  **Next step (2026-12-07):** the speed work is closed (the B to E investigation is
  measured and decided; Task 40 is in). QUEUED FOR THE NIGHT OF 2026-12-07 (ruling
  R149; the readings C1 and C3 of 2026-12-04 06:38:21 stand as written): B0049, B0053
  and B0200 as full raw volumes with da7605c, then raw B0304 with `start=multiscale`,
  three workers and a budget of at most 16,200 s, stopped at 07:00
  (`speed_probes/run_queue.sh benchmarks/output/feasible_side_edge_probe/night9_queue.txt
  "2026-12-08 05:30"` behind a wait for 22:00; items `speed_probes/night9_items.sh`;
  log `night9.log`; a volume starts below 60 % of total CPU with 26 GB free, B0304
  with 28 GB: ruling R150). WHEN THEY ARE READ: each array against its array of
  ccb76e6 (the same bits expected; a difference is read as T1b was), the cohort's table
  at the top of the note's section 0 rewritten on one code (times only from runs with a
  clean load log), and B0304's lines beside the yardsticks of the reading. Left to the
  user: option A (the memory's speed in the machine's set-up); the step limit of the
  first planes; what becomes of the branch. Not taken and written down: buffers reused
  in the start, threads for the start (1 % of a volume each); the one-card-process
  design for the graphics card (a library, other results; projected, not built).
  **Next step (2026-12-08):** THE NIGHT OF 2026-12-07 IS READ (the note, section 7 and
  7a; the ledger, 2026-12-08 05:55:10). C1 met: B0049, B0053 and B0200 with da7605c
  are certified and the same bits as with ccb76e6; their walls (52, 50 and 61 min) ran
  beside another session's test runs and stand in the cohort's table as upper bounds
  (ruling R151). C3 met: raw B0304 with `start=multiscale` left a certified field with
  the landmarks at 3.40 px median and 75.9 % within 10 px, L2 32,838, after one level
  of four in a budget of 4.5 hours: the best field of any route on that brain. QUEUED
  FOR THE NIGHTS FROM 2026-12-08 (ruling R152; reading C4 in the ledger, 2026-12-08
  06:01:26): the same run to the end of its four levels, two workers (about 26 GB;
  three took about 32 and left 2 GB free), no budget, stopped at the end of a level
  after 03:30 or at 07:00, and continued with `resume=1` on the next night
  (`speed_probes/night10_items.sh da7605c b0304full 2026-12-09T03:30 2026-12-09T07:00 2
  start=multiscale` through `speed_probes/run_queue.sh
  benchmarks/output/feasible_side_edge_probe/night10_queue.txt "2026-12-09 04:30"`
  behind a wait for 22:00; log `night10.log`; folder
  `benchmarks/output/feasible_side_raw_full_b0304_start_multiscale_full_da7605c/`).
  EACH MORNING: read night10.log against C4 (every report certified; the start and the
  first level equal the lines of the night of 12-07); if levels are left, write the
  next night's queue file with the same command and the next dates (the item continues
  the run by itself); when all four are there, read the bands beside the tables of the
  note's 7a and bring the cohort table's last row and 7b item 15 up to date. Left to
  the user: as on 2026-12-07, and whether `start=multiscale` should be more than an
  option (the note, 7b item 15).
  **Next step (2026-12-10):** RAW B0304 IS RUN TO THE END OF ITS FOUR LEVELS AND READ
  (the note, section 7 and 7a "The same field to the end of its four levels"; the
  ledger, 2026-12-10). C4 met: every report certified, the start and the first level
  equal those of 2026-12-07 value for value, the second night continued from the
  record. The result, with `start=multiscale`, two workers, 11.4 hours of run time
  over the nights of 2026-12-08 and 12-09: L2 26,566 to the raw field, 12.1 % of the
  voxels moved more than 0.5 px, the landmarks at 1.44 px median with 80.4 % within
  10 px; planes 216 to 408 as an ordinary brain, planes 120 to 192 far (20 to 28 px).
  All seven cohort brains are certified with da7605c (the cohort table of the note,
  section 0). Memory: up to 32.6 GiB with two workers (my 26 was wrong). The last
  report left the result in `<tag>.saved.435d7iye.npy` (exit status 3: the backup
  client held `<tag>.npy`); a wait in the night of 2026-12-10 puts it in place with
  the same command and `resume=1` (ruling R153; the ledger says how it ended).
  NOTHING IS QUEUED. Left to the user: whether `start=multiscale` should be more than
  an option (the note, 7b item 15, with the finished numbers); the memory speed in the
  machine's set-up; the step limit of the first planes; what becomes of the branch.
  **Next step (2026-12-10, afternoon; it qualifies every "certified" above):** asked by
  the user whether this is now a viable and publishable 3D method, the seven final
  fields were counted with the measures other groups use (the note, section 0, the
  bullet "READ THIS FIRST"; the ledger, 2026-12-10 13:55 and after). Each passes the
  6-tet test FSP enforces and still has 18,603 to 26,413 voxels with a non-positive
  central-difference Jacobian and 0.37 to 0.56 % of its cells with a non-positive
  Jacobian at a corner, where the trilinear map folds; the pin chain's fields pass both
  on all six brains (and fold strictly inside 391 cells of B0039 by the whole-cell test
  of the trilinear map). In 2D there is no such gap. The cause is the 3D test (6 Kuhn
  tetrahedra are not the 3D analogue of the 2D corner test), not the method. NOTHING IS
  BUILT OR QUEUED FOR IT (ruling R154: told to the user first). The user's decision
  (the note, 7b item 16): which test a corrected 3D volume has to pass, and whether to
  make FSP's 3D test a table and measure the corner version and the whole-cell version
  (crops, one band, then one volume at night, each behind a reading written first).
  Until then FSP is not moved into the package and no 3D result of it is called "0
  folds" without naming the test. The measurement scripts are in the branch (ruling
  R155): `feasible-side-scripts/other_measures.py`, `other_measures_bands.py`,
  `whole_cell.py`.
  **Next step (2026-12-10, evening):** THE TRIAL OF STRONGER 3D TESTS IS RUN AND READ
  (the note, section 5.11 and the second bullet of "WHERE THINGS STAND NOW" in section 0;
  the ledger, 2026-12-10 15:02 and after; the user's go: "Sure. Let's try it. I do not
  want to use the pin chain, that is only  for comparison if at all and not for
  methods."). In scratch copies, on the 14 small 3D crops: more tetrahedra do not make
  the trilinear map fold-free (963, 814 and 1 cells of 129,501 still fold inside under
  14, 16 and 32 tetrahedra a cell); the whole-cell condition (27 coefficients a cell)
  does, on every output; with the six and the two central tetrahedra kept beside it (35
  conditions) an output passes the six, the ten and the whole-cell test at once, about
  10 % farther from the input in L2 than today's FSP (median; 1 to 41 % over the crops)
  and at no more Newton steps. The tet arms are a table in the compiled solver (1.6
  times today's time a step for 16 conditions); the whole-cell arms ran on the NumPy
  path only and need a new element in the compiled kernels (their time is a guess: 5 to
  8 times today's). NOTHING IS BUILT OR QUEUED (ruling R166). Asked of the user with the
  table: which arm, if any (the note, 7b item 16: my pick is all three tests, after one
  band and one whole brain under six + ten with the scratch copy that exists); and
  whether that band and night run may go ahead. The trial's scripts, diffs and tables
  are in the branch: `feasible-side-scripts/tets_trial/`.
  **Next step (2026-12-10, 18:15):** THE USER ANSWERED AT 17:15 ("Investigate A, overnight
  brains is a big ask. Is this true? \nAnd yes you may"; rulings R167 to R176). A = the
  35 conditions (all three tests). Done the same evening, as throwaway code outside
  this plan's tasks (the note, section 5.11 "The evening", and the third bullet of
  "WHERE THINGS STAND NOW"): a scratch solver whose start keeps nothing per condition
  (`fsp_tets_c.py`), a table of 34 tetrahedra, and a COMPILED CELL ELEMENT for A
  (`cell_kernels.py`), checked against the NumPy reference and against the tetrahedron
  solver. A on all 14 crops: no cell fails any test, L2 1.14 times today's (median),
  668 Newton steps against 741, 3.2 to 3.5 times today's time. "A night a brain" was a
  guess; the estimate now is 3 to 4.5 hours with four workers. QUEUED FOR THE NIGHT OF
  2026-12-10 (22:00 to 07:00, nothing new after 03:30; readings N1 to N7 in the ledger):
  one full-size slab timed under 6, 16, 34 and A; whole raw B0039 under 16, then under A,
  then under 34 if there is room. THEN: read the night against N1 to N7, report to the
  user, and the user decides which arm is built for real (through a design document,
  a plan and reviews; nothing of the evening's code is kept without that).
  **Next step (2026-12-10, 19:10):** THE USER CHOSE A ("A, and sure run it tonight";
  rulings R179, R180). The design for building it is
  `docs/superpowers/specs/2026-12-10-fsp-3d-all-tests-design.md` (a draft: the night's
  numbers go into its section 9, then it goes to the user; after their approval it gets
  its own plan and tasks). Nothing is built before that.
  **Next step (2026-12-11, morning):** THE NIGHT OF 2026-12-10 IS READ (rulings R181 to
  R185; the note, section 0 "THE NIGHT IS READ" and section 5.11 point 9; the design's
  section 9). Whole raw B0039 under A with four workers passes the six, the ten, the usual
  check and the whole-cell test (every count 0; all 76,491,415 cells proven positive) in
  2 h 55 min, measured while other programs loaded the PC (about 2 h 35 to 2 h 40 min on a
  quiet machine, a rough estimate; today 49 min; 16 tetrahedra 87 min with 38,756 cells
  still folding inside; 34 tetrahedra 2 h 37 min with one cell still folding inside, a
  comparison row). "A night a brain" is not true. Away from the first planes A is 1.18
  times today's L2, with a median landmark distance of 0.23 px against 0.15 px. The
  whole-brain L2 does not compare versions (its first 24 planes are 99 % of it and stop
  at the step limit): distance is reported in three parts. THE DESIGN IS WITH THE USER
  FOR APPROVAL. A has its own plan, drafted as a document only on 2026-12-11 (07:20):
  `docs/superpowers/plans/2026-12-11-fsp-3d-all-tests.md` (its test code checked before the
  build: `feasible-side-scripts/plan_checks/`). After the approval: its tasks with reviews;
  by day light work only, whole volumes at night. Nothing is built before the approval; the
  night's code stays throwaway.
- **Open with the user (2026-12-01 10:05, superseded by the line above):** nothing blocks. Theirs after study F: the
  default of the wide form; the step cap of the first band; removal of the floor or of
  `near` if one is shown not to be needed. The audit's list of what could be deleted
  (about 600 to 700 lines: the wide form, the resilience of a run, option checks written
  three times, reference branches) is not acted on: the wide form is being measured, the
  resilience guards runs of an hour on a shared machine, and the rest is small.
- **Task 26 (`benchmarks/output/feasible_side_raw_full_b0039_ms/`). DONE 2026-11-24 11:42:** certified;
  the volume at L2 7,413 against 10,627, the first band 7,375 against 10,600 (-30 %), every
  band closer; the first band's landmarks WORSE (residual median 4.66 px against 3.91 px,
  78 % against 86 % within 10 px; the rule did not ask this); the time not readable
  (another project's jobs from the second level on; the start and first level 2,804 s
  against 3,150 s). THE USER DECIDED 2026-11-24: "keep the default to keep it simple": the
  identity start stays the default, `start=multiscale` an option. It was: a full
  raw B0039 volume with `start=multiscale` on bb715b7, four workers, against Task 24
  (rule in the ledger: certified; the first band at most 9,540; no ordinary band more
  than 0.5 % farther; the whole at most 7,126 s). Its ground (two
  probes of 2026-11-24: on the first band the multiscale start alone ends where the
  identity start and four levels end, L2 10,978 against 10,723, in four minutes; on the
  96-plane cut of ordinary bands it ends 0.26 % closer in 12 % less time). Its reading is
  written before the run, against Task 24. The default start is not changed by that run:
  it stays the identity start until the user decides (R35).
- **Not taken, recorded:** the start in the pool (not needed once its loop is compiled);
  SciPy's own block storage (6 %); a hand-written compiled CG loop (about 4 % of a run for
  a change of rounding).
- **Candidate behind a gate (G6), TAKEN UP 2026-11-24 as Task 23 (above):** one compiled assembly of the Newton matrix
  from element matrices (the COO path of the curvature term and the sparse algebra are
  28 % of a first-band step; it changes rounding). The earlier statement here that the
  sparse assembly is a small part of a step was true of the small artefacts, not of a
  large slab.
- Done without a task: the census of a report (10 s for a full volume since numba is
  installed: the package's compiled kernels).

## Deferred: the authors' 3D program

Not planned here, recorded so it is not rediscovered. The machine does have a C++ compiler: Visual Studio 18 Community with MSVC 14.44 / 14.50 / 14.51 (`C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`), only not on the Git-Bash path, so the earlier "blocked, no compiler" status was wrong. `cpp/untangle3d.cpp` takes `init.mesh reference.mesh [result.mesh]`, locks every boundary vertex, and its CMake file needs `cmake<4` (pip offers 3.31.10) and skips OpenMP on Windows. The same build yields `untangle2d`, which reads triangle meshes from `.obj` and would lift the size limit of the Python listing. The border finding above applies in 3D as well: pick volumes whose outer layer is fold-free rather than padding with a collar.
