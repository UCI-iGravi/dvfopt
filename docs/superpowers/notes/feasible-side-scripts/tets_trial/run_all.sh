#!/bin/bash
# The trial's runs: every small 3D artefact under every arm, one at a time, one thread.
cd "$(dirname "$0")"
PY=/c/Users/Andy/Documents/GitHub/UCI-iGravi/deformation-field-processing/.venv/Scripts/python.exe
D=../../../data/dvfs
echo "start $(date '+%Y-%m-%d %H:%M:%S')"
for f in $D/testcases_3d/slice090_5x10x10.npy $D/testcases_3d/slice200_5x10x10.npy $D/testcases_3d/slice350_5x10x10.npy \
         $D/crops_3d/sub20.npy $D/crops_3d/sliver.npy $D/crops_3d/twist.npy $D/crops_3d/moderate.npy $D/crops_3d/cluster.npy \
         $D/crops_3d/B0304_moderate.npy $D/crops_3d/B0032_moderate.npy $D/crops_3d/B0049_moderate.npy \
         $D/crops_3d/B0053_moderate.npy $D/crops_3d/B0200_moderate.npy $D/crops_3d/B0213_moderate.npy; do
  tag=$(basename $f .npy); tag=${tag%_5x10x10}
  for arm in in 6 14 32; do
    $PY -u tets_trial.py $arm $f $tag 2>&1 | tail -3
  done
done
echo "end $(date '+%Y-%m-%d %H:%M:%S')"
