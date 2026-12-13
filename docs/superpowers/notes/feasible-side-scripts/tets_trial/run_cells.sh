#!/bin/bash
# The trial's NumPy-path runs: tet tables and cell elements, one at a time, one thread.
#   bash run_cells.sh "ARMS" "TAGS"      a run whose record exists is skipped
cd "$(dirname "$0")"
PY=/c/Users/Andy/Documents/GitHub/UCI-iGravi/deformation-field-processing/.venv/Scripts/python.exe
D=../../../data/dvfs
ARMS=${1:-"t6 c6 t14 t32 c27 c33 c64"}
TAGS=${2:-"slice090 slice200 slice350 sub20 sliver twist moderate"}
echo "start $(date '+%Y-%m-%d %H:%M:%S') arms: $ARMS tags: $TAGS"
for tag in $TAGS; do
  case $tag in slice*) f=$D/testcases_3d/${tag}_5x10x10.npy;; *) f=$D/crops_3d/$tag.npy;; esac
  for arm in $ARMS; do
    if [ -f runs_numpy/${tag}_a${arm}.json ]; then echo "$tag arm $arm: record exists, skipped"; continue; fi
    $PY -u cells_trial.py $arm $f $tag 2>&1 | tail -3
  done
done
echo "end $(date '+%Y-%m-%d %H:%M:%S')"
