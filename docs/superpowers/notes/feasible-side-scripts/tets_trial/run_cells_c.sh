#!/bin/bash
# Trial of 2026-12-10, evening (throwaway): bash run_cells_c.sh ARM "TAGS" [out_dir]
# (cell_kernels.py through cells_c_trial.py; records in runs_cells/). Skips a run whose record exists.
PY=/c/Users/Andy/Documents/GitHub/UCI-iGravi/deformation-field-processing/.venv/Scripts/python.exe
D=../../../data/dvfs
O=${3:-runs_cells}
echo "start $(date '+%Y-%m-%d %H:%M:%S') arm: $1 tags: $2 out: $O"
for t in $2; do
  case $t in slice*) p=$D/testcases_3d/${t}_5x10x10.npy;; *) p=$D/crops_3d/$t.npy;; esac
  [ -f $O/${t}_a$1.json ] && continue
  $PY -u cells_c_trial.py $1 $p $t $O 2>&1 | tail -n 1
done
echo "end $(date '+%Y-%m-%d %H:%M:%S')"
