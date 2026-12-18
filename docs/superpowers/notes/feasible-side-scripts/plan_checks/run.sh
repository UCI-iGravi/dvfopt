#!/bin/bash
# The checks behind "Checked before the build" in the plan
# docs/superpowers/plans/2026-12-11-fsp-3d-all-tests.md (a record of 2026-12-11; nothing here
# is imported by the solver or its tests). They run the plan's test code and the claims of
# its tests on what exists BEFORE the build: the untouched solver (fsp_local.py, CODE
# 045f8c4d9c0d), the two counting scripts, and the throwaway kernels of the trial of
# 2026-12-10 (cell_kernels.py, git-ignored, in the main checkout). Light: small fields, about
# a minute. From the root of the main checkout:
#   bash <this file> > <this folder>/results.txt 2>&1
set -u
PY=.venv/Scripts/python.exe
WT=C:/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d
S=$WT/docs/superpowers/notes/feasible-side-scripts
C=$S/plan_checks
TRIAL=benchmarks/output/feasible_side_tets_trial
PLAN=$WT/docs/superpowers/plans/2026-12-11-fsp-3d-all-tests.md
TMP=$(mktemp -d)

echo "== 1. the plan's python blocks compile (number, line, lines, first line)"
$PY "$C/plan_blocks.py" "$PLAN" "$TMP/blocks"
echo "== 2. the plan's code under the branch's ruff rules (check, then format)"
$PY "$C/join_blocks.py" "$TMP/blocks" "$TMP/joined"
$PY -m ruff check --config "$WT/pyproject.toml" --no-cache "$TMP/joined" | tail -1
$PY -m ruff format --check --config "$WT/pyproject.toml" --no-cache "$TMP/joined" | tail -1
echo "== 3. Task 2: today's printed lines of the counting scripts are the expected ones"
$PY "$C/count_ref.py" "$S" "$TMP/ref.npy" > "$TMP/ref.txt"
$PY "$C/lines_check.py" "$TMP/blocks/block02.py" "$TMP/ref.txt"
echo "== 4. the untouched solver: the start alone on both paths, the reports, a field that"
echo "==    passes the six only, a field that already passes"
mkdir -p "$TMP/fields"
$PY "$C/premise_check.py" "$S" "$TMP/fields" | grep -v '^t ' | sed 's#[A-Za-z]:/[^ ]*/fields/#fields/#'
echo "== 5. Tasks 4 and 6: the plan's test code on the trial's kernels (a stand-in module)"
FSP_CELL=c35 $PY "$C/premise_tests.py" "$TRIAL" "$S" "$TMP/blocks"
FSP_CELL=c6 $PY "$C/premise_tests.py" "$TRIAL" "$S" "$TMP/blocks"
echo "== 6. Task 7: the start without values against the NumPy loop; the step-length filter;"
echo "==    Task 5: the regions"
FSP_CELL=c35 $PY "$C/premise_start.py" "$TRIAL" "$S"
FSP_CELL=c35 $PY "$C/premise_refused.py" "$TRIAL" "$S"
echo "== 7. Task 8: every case under the 35 conditions (wall times vary), a run cut by its"
echo "==    budget, the six as cell conditions against the six"
FSP_CELL=c35 $PY "$C/premise_all.py" "$TRIAL" "$S" "$TMP/fields"
FSP_CELL=c35 $PY "$C/premise_budget.py" "$TRIAL"
FSP_CELL=c6 $PY "$C/premise_c6.py" "$TRIAL" "$S"
rm -rf "$TMP"
