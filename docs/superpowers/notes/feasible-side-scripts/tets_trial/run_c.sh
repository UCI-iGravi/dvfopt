#!/bin/bash
# Trial of 2026-12-10, evening (throwaway): bash run_c.sh ARM "TAGS"  (fsp_tets_c.py; records in runs_c/)
# Skips a run whose record exists.
PY=/c/Users/Andy/Documents/GitHub/UCI-iGravi/deformation-field-processing/.venv/Scripts/python.exe
D=../../../data/dvfs
echo "start $(date '+%Y-%m-%d %H:%M:%S') arm: $1 tags: $2"
for t in $2; do
  case $t in slice*) p=$D/testcases_3d/${t}_5x10x10.npy;; *) p=$D/crops_3d/$t.npy;; esac
  [ -f runs_c/${t}_a$1.json ] && continue
  $PY -u tets_c_trial.py $1 $p $t 2>&1 | tail -n 1
done
echo "end $(date '+%Y-%m-%d %H:%M:%S')"
