# The trial of 2026-12-10: stronger 3D tests on the crop pack (throwaway code)

What it measured and what it says: the note
[2026-11-17-3d-review-feasible-side-projection.md](../../2026-11-17-3d-review-feasible-side-projection.md),
section 5.11 (and 7b, item 16, for the decision it feeds). Every reading was written in the ledger
before its runs (entries of 2026-12-10 from 15:02 on, rulings R156 to R166).

**Nothing here is part of the solver.** These files are the record of what ran. They ran from a
git-ignored run folder in the main checkout, `benchmarks/output/feasible_side_tets_trial/`, and
their paths assume that place (four levels up to the folder that holds both checkouts, the
tracked scripts one folder above this one on `sys.path`). The outputs, records and logs are there:
`runs/` (compiled arms 6, 14, 32 and the input's counts), `runs_b/` (arm 16), `runs_numpy/`
(t6, t14, t32, c6, c27, c33, c64), `runs_numpy_b/` (c35), `runs_numpy_mw/` (the side check).

## The scratch solvers

`fsp_tets.py` = the tracked `../fsp_local.py` (the file of commit da7605c) + `fsp_tets.diff`: the
tetrahedra of a cell become a table chosen by `FSP_TETS` = 6, 14 or 32. `fsp_tets_b.py` =
`fsp_tets.py` + `fsp_tets_b.diff`: the table 16 (the six, the 8 corner and the 2 central
tetrahedra), a central tetrahedron entering with the factor 1/2. To rebuild them in the run folder
(both diffs are unified diffs against LF line endings; this was checked on the day):

```bash
tr -d '\r' < ../fsp_local.py > fsp_tets.py && patch fsp_tets.py < fsp_tets.diff
cp fsp_tets.py fsp_tets_b.py && patch fsp_tets_b.py < fsp_tets_b.diff
```

## The files

| File | What it is |
|---|---|
| `tets_trial.py` | one compiled run of `fsp_tets.py` under a table (or the input's counts), with every count made apart from the solver: `measure()` |
| `check_copy.py` | check C1: under the table of six the scratch copy gives the tracked solver's output bit for bit |
| `run_all.sh`, `tets_table.py` | the batch over the 14 crops for arms in, 6, 14, 32, and its table (`table_tets.md`) |
| `cell_mesh.py` | cell elements for the solver's NumPy path: a condition is a weighted sum of determinants of three cell edges on up to 8 corners (the 27 Bernstein coefficients, the six, all 64); `python cell_mesh.py` is its self-check |
| `cells_trial.py`, `run_cells.sh`, `cells_table.py` | one NumPy-path run under a tet table (t6, t14, t32) or cell elements (c6, c27, c33, c64), the batch, and its table (`table_cells.md`) |
| `cells_trial_mw.py` | the side check: c33 with the curvature term added up member by member |
| `central_trial.py`, `run_central.sh` | the two arms with the central pair: 16 (compiled, `fsp_tets_b.py`) and c35 (NumPy path); `python central_trial.py selfcheck` |
| `final_table.py` | every arm under every check, from the stored outputs (`final_table.md`) |
| `sample_check.py` | a brute-force sample of the trilinear cell map on every stored output (`sample_check.txt`) |

All of it runs with the main checkout's `.venv/Scripts/python.exe`, one thread, in minutes on the
compiled path (the 14 crops under one arm: about 3 minutes) and in minutes to a quarter of an hour
a crop on the NumPy path.

## The evening of 2026-12-10: 34 tetrahedra, a start that keeps nothing per condition, the compiled cell element

After the user's answer of 17:15 ("Investigate A, overnight brains is a big ask. Is this true?
\nAnd yes you may"). The note, section 5.11, "The evening"; ledger entries 17:15:03 and 18:11:20
(rulings R167 to R176, readings N1 to N7). Throwaway code still; records in `runs_c/`,
`runs_cells/`, `runs_cells_v2/` of the same run folder.

| File | What it is |
|---|---|
| `make_tets_c.py` | builds the third scratch solver `fsp_tets_c.py` from `fsp_tets_b.py` (`python make_tets_c.py` in the run folder): the table 34 (six + 8 corner + 18 other + 2 central tetrahedra) and a compiled start that keeps nothing per tetrahedron of the whole field (tables 6, 14, 16, 32 give the stored outputs bit for bit) |
| `tets_c_trial.py`, `run_c.sh` | one crop run of `fsp_tets_c.py` under a table with every count, and the batch |
| `cell_kernels.py` | the compiled cell element: a condition is a weighted sum of determinants of three cell edges on the 8 corners of a cell; `FSP_CELL` = `c35` (27 Bernstein coefficients + six + central pair: all three tests), `c33`, `c27`, `c6`, `c34`. `install()` patches the module `fsp_tets_c` (mesh, values, start, gradients, step-length filter, curvature, assembly, regions). `python cell_kernels.py` is its self-check (run it once per `FSP_CELL`) |
| `fsp_cells.py` | the runner: `python -u fsp_cells.py IN.npy TAG slab=24 workers=4 out=DIR` (the options of `fsp_tets_c.py`; the element is installed at import, so spawn workers have it) |
| `cells_c_trial.py`, `run_cells_c.sh`, `compare_cells.py` | one crop run under the cell element with every count, the batch, and the comparison with the stored references (c6 against table 6, c34 against table 34, c33 and c35 against the NumPy records) |
| `profile_arms.py` | seconds per solver function for a crop under a table or the cell element |
| `probe_first_band.py` | the set sizes of the first Newton steps on a full-size band under table 6 (what a worker's memory depends on) |
| `night12_items.sh`, `night12c_items.sh`, `night12_queue.txt` | the items and the queue of the night of 2026-12-10 (copies; they ran from the plan workspace's `speed_probes/` through its `run_queue.sh`): `band ARM NAME FILE` (one worker, timed) and `volume ARM STOP` (the slab driver on raw B0039); the `c` file runs an ARM that starts with `c` through `fsp_cells.py` |

To rebuild `fsp_tets_c.py`: make `fsp_tets.py` and `fsp_tets_b.py` as above, then
`python make_tets_c.py`.
