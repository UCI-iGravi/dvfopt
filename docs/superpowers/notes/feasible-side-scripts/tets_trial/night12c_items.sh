#!/usr/bin/env bash
# Items for run_queue.sh for the night of 2026-12-10 (ledger 2026-12-10, rulings R167 to R171):
# the throwaway solver of the trial of stronger 3D tests at full plane size. The solver is
# benchmarks/output/feasible_side_tets_trial/fsp_tets_c.py: the tetrahedra of a cell are a table
# chosen by FSP_TETS (6, 14, 16, 32, 34), and its start keeps nothing per tetrahedron.
# night12c_items.sh (written 2026-12-10 in the evening, ledger of that evening): the same items,
# and an ARM that starts with c (c35, c33, c34, c6) runs the compiled cell element instead:
# fsp_cells.py = fsp_tets_c.py with the kernels of cell_kernels.py (FSP_CELL=ARM) in place of the
# tetrahedron ones. c35 is option A: the 27 coefficients of the whole-cell test + the six +
# the two central tetrahedra.
#   band ARM NAME FILE.npy   a band of 24 planes through the slab driver with one worker
#                            (slab=24 workers=1: the code path of a volume's slab), then the
#                            counts under every test (other_measures.py, whole_cell.py).
#                            Output: benchmarks/output/feasible_side_tets_night/band_NAME_aARM/
#                            (a folder of an earlier try is moved aside to ...tryN first; with
#                            REUSE=1 a band that ended clean is kept and nothing runs).
#   volume ARM STOP          raw B0039 under the table ARM, slab=24, two to four workers: as
#                            many as fit the free memory by 1.5 x the peak of that table's band run
#                            (band_typ_aARM, made here first when it is missing). Its process
#                            tree is stopped at STOP if it still runs (the record keeps the
#                            finished levels). Then the readers: raw_full_read.py,
#                            other_measures.py, whole_cell.py (not after STOP).
#                            Output: benchmarks/output/feasible_side_tets_night/vol_b0039_aARM/
# Dates as `date -d` reads them, without a space (2026-12-11T07:00), so that a queue line
# needs no quotes.
# usage: bash night12c_items.sh ITEM [ARG...]
SP="$(cd "$(dirname "$0")" && pwd)"  # before the cd below: $0 may be a relative path
SELF="$SP/$(basename "$0")"
cd "c:/Users/Andy/Documents/GitHub/UCI-iGravi/deformation-field-processing" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
unset FSP_FREEZE FSP_FREEZE_LOG FSP_WIDE FSP_WIDE_IN FSP_WIDE_LOG FSP_SFLOOR FSP_PD FSP_COMPILED FSP_TANGENT FSP_TANGENT_LOG FSP_SETTLED FSP_HOLD2 FSP_POLISH FSP_POLISH_LOG
unset FSP_HOOKS FSP_F32 FSP_SYM FSP_QCHECK FSP_COLOUR FSP_MGDUMP FSP_MGDUMP_CALLS FSP_START_THREADS FSP_START_CLOCK FSP_TETS FSP_CELL
PY=.venv/Scripts/python.exe
W="C:/Users/Andy/Documents/GitHub/UCI-iGravi/dvfopt-fsp2d"
B=benchmarks/output
T=$B/feasible_side_tets_trial
N=$B/feasible_side_tets_night
IN=$B/feasible_side_inputs
TYP=$IN/b0039_raw_z252_276.npy; BN=typ; VIN=$IN/b0039_raw_full.npy; VN=b0039; SL=24; MAXW=4; RES=13
# SMOKE=1: the volume item on a crop (three slabs of 8, two workers, no reader against the raw
# field), to see that the lines run; nothing of it is a result
if [ "${SMOKE:-0}" = 1 ]; then TYP=data/dvfs/crops_3d/twist.npy; BN=smoke; VIN=$TYP; VN=smoke; SL=8; MAXW=2; RES=0; fi
item="${1:?ITEM}"; shift
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }
levels_wall() {  # levels_wall RUN.log: the last DONE minus the start's DONE
  "$PY" -c "import re,sys; t=[int(m.group(1)) for m in re.finditer(r'level \S+ DONE t=(\d+)s', open(sys.argv[1], encoding='utf-8', errors='replace').read())]; print(f'levels {t[-1] - t[0]} s (start {t[0]} s, whole {t[-1]} s, {len(t) - 1} levels)' if len(t) > 1 else 'no finished level')" "$1" 2>&1
}
stop_tree() {  # stop_tree OUT: stop the oldest python whose command line holds out=OUT, with its children
  local out=$1 wpid cl
  wpid=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'python.exe' -and \$_.CommandLine -like '*out=$out*' } | Sort-Object CreationDate | Select-Object -First 1).ProcessId" 2>/dev/null | tr -d '\r')
  cl=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter 'ProcessId=$wpid').CommandLine" 2>/dev/null)
  case "$cl" in
    *"out=$out"*) say "stopping Windows PID $wpid and its children (its command line holds out=$out)"; taskkill //PID "$wpid" //T //F ;;
    *) say "no process holds out=$out (PID ${wpid:-none}); nothing stopped" ;;
  esac
}
freeze() {  # freeze OUT: the code of a run, frozen in its folder (the tracked scripts + the scratch solver)
  mkdir -p "$1/code" || return 1
  git -C "$W" archive HEAD docs/superpowers/notes/feasible-side-scripts | tar -x -C "$1/code" --strip-components=4 || return 1
  cp "$T/fsp_tets_c.py" "$T/cell_kernels.py" "$T/fsp_cells.py" "$1/code/" || return 1
  cp "$SP/../run_with_memlog.sh" "$SP/../current_field.py" "$SP/../raw_full_read.py" "$SELF" "$1/" || return 1
  [ -f "$1/code/fsp_probe.py" ] && [ -f "$1/code/other_measures.py" ] && [ -f "$1/code/whole_cell.py" ]
}
counts() {  # counts OUT TAG: the field of the record under the other tests; 0 when every level is there
  local fld levels all
  read -r fld levels all <<< "$("$PY" "$1/current_field.py" "$1" "$2" 2>/dev/null)"
  say "$2: the record holds ${levels:-no} levels, the start included (every level asked for: ${all:-no}); its field is ${fld:-none}"
  [ "$all" = yes ] && [ -f "$fld" ] || return 1
  "$PY" "$1/code/other_measures.py" "$fld" > "$1/other_measures.txt" 2>&1
  "$PY" "$1/code/whole_cell.py" "$fld" > "$1/whole_cell.txt" 2>&1
  grep -h -v 'self-check\|selfcheck' "$1/other_measures.txt" "$1/whole_cell.txt" | cut -c1-230
}
peak_kb() {  # peak_kb RUN.mem: the largest single python working set of the log, in kB
  sed -E 's/.*python_ws_kb=//' "$1" | grep -E '^[0-9]+$' | sort -n | tail -n 1
}
solver() {  # solver ARM: sets SOLVER (the script in a run's code folder) and exports its table or element
  case "$1" in
    c*) SOLVER=fsp_cells.py; export FSP_CELL=$1 FSP_TETS=6 ;;
    *) SOLVER=fsp_tets_c.py; export FSP_TETS=$1 ;;
  esac
}
case "$item" in
  band)  # band ARM NAME FILE
    arm=${1:?ARM}; name=${2:?NAME}; f=${3:?FILE}
    solver "$arm"
    tag=band_${name}_a$arm; out=$N/$tag
    [ -f "$f" ] || { say "$tag: no such band: $f"; exit 1; }
    if [ -e "$out" ]; then
      if [ "${REUSE:-0}" = 1 ] && [ -f "$out/ok" ]; then say "$tag ended clean before: kept"; exit 0; fi
      n=1; while [ -e "$out.try$n" ]; do n=$((n + 1)); done
      mv "$out" "$out.try$n" || { say "$tag: the earlier folder could not be moved aside"; exit 1; }
      say "$tag: the earlier folder is now $out.try$n"
    fi
    freeze "$out" || { say "$tag: the code could not be frozen"; exit 1; }
    typeperf '\Processor(_Total)\% Processor Time' '\Memory\Committed Bytes' '\Memory\Commit Limit' '\Memory\Available MBytes' -si 10 -sc 12000 -o "$out/load.csv" -y > /dev/null 2>&1 &
    tp=$!
    # the compiled kernels are made before the clock: a small crop through the same frozen copy
    # (mg_min=1: the multigrid's kernels too); numba keeps them beside the copy
    "$PY" -u "$out/code/$SOLVER" data/dvfs/crops_3d/sub20.npy warm slab=8 workers=1 mg_min=1 "out=$out/warm" > "$out/warm.log" 2>&1
    say "start: $tag, input $f, table $arm, slab=24 workers=1 (the warm-up on sub20: exit $?, $(grep -c DONE "$out/warm.log") reports)"
    bash "$out/run_with_memlog.sh" "$out" run 10 -- "$PY" -u "$out/code/$SOLVER" "$f" "$tag" slab=24 workers=1 "out=$out"
    st=$?
    kill "$tp" 2>/dev/null
    say "$tag: exit $st; $(levels_wall "$out/run.log"); $(grep -E 'phase 0' "$out/run.log" | head -n 1 | cut -c1-170)"
    say "$tag, the last report: $(grep -E 'DONE' "$out/run.log" | tail -n 1 | cut -c1-260)"
    peak_kb "$out/run.mem" > "$out/peak_kb"
    say "$tag: the largest python working set $(cat "$out/peak_kb") kB"
    if { [ "$st" = 0 ] || [ "$st" = 3 ]; } && counts "$out" "$tag"; then : > "$out/ok"; else say "$tag did NOT end clean"; exit 1; fi
    ;;
  volume)  # volume ARM STOP
    arm=${1:?ARM}; STOP=${2:?STOP}
    solver "$arm"
    stop=$(date -d "$STOP" +%s) || { echo "STOP: cannot read $STOP"; exit 1; }
    tag=vol_${VN}_a$arm; out=$N/$tag
    [ -e "$out" ] && { say "$out exists already: not run"; exit 0; }
    band=$N/band_${BN}_a$arm
    [ -f "$band/ok" ] || REUSE=1 bash "$SELF" band "$arm" "$BN" "$TYP"
    [ -f "$band/ok" ] || { say "$tag: NOT started, the band of table $arm did not end clean"; exit 0; }
    peak=$(cat "$band/peak_kb"); free=$(typeperf '\Memory\Available MBytes' -sc 1 | sed -n '3p' | cut -d'"' -f4 | cut -d. -f1)
    # the caller holds the field, its copy for a report and the census (about 10 GB); 3 GB are left alone
    # a worker: one and a half times the typical band's peak (the first band's system is larger)
    [ "${peak:-0}" -gt 0 ] && [ "${free:-0}" -gt 0 ] || { say "$tag: NOT started, no memory figures (band peak ${peak:-none} kB, free ${free:-none} MB)"; exit 0; }
    w=$(( (free - RES * 1024) * 1024 / (peak * 3 / 2) ))
    [ "$w" -gt "$MAXW" ] && w=$MAXW
    say "$tag: the band's largest working set $peak kB, $free MB free now: $w workers"
    if [ "$w" -lt 2 ]; then say "$tag: NOT started, the memory does not carry two workers"; exit 0; fi
    if [ "$VN" = b0039 ] && [ $(( stop - $(date +%s) )) -lt 3600 ]; then say "$tag: NOT started, less than an hour is left before $STOP"; exit 0; fi
    freeze "$out" || { say "$tag: the code could not be frozen"; exit 1; }
    typeperf '\Processor(_Total)\% Processor Time' '\Memory\Committed Bytes' '\Memory\Commit Limit' '\Memory\Available MBytes' -si 30 -sc 12000 -o "$out/load.csv" -y > /dev/null 2>&1 &
    tp=$!
    say "start: $tag, input $VIN, table $arm, slab=$SL workers=$w; stopped at $STOP if it still runs"
    bash "$out/run_with_memlog.sh" "$out" run 60 -- "$PY" -u "$out/code/$SOLVER" "$VIN" "$tag" "slab=$SL" "workers=$w" "out=$out" > "$out/memlog.txt" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      sleep 60
      if [ "$(date +%s)" -ge "$stop" ] && kill -0 "$pid" 2>/dev/null; then
        say "$tag: it is $STOP and the run is not over"
        stop_tree "$out"
        break
      fi
    done
    wait "$pid"; st=$?
    kill "$tp" 2>/dev/null
    cat "$out/memlog.txt"
    say "$tag: exit $st; $(levels_wall "$out/run.log"); $(grep -E 'phase 0' "$out/run.log" | head -n 1 | cut -c1-170)"
    say "$tag, the last report: $(grep -E 'DONE' "$out/run.log" | tail -n 1 | cut -c1-260)"
    say "$tag: refused allocations tried again: $(grep -c 'an allocation was refused' "$out/run.log"); pools rebuilt: $(grep -c 'the pool of workers broke' "$out/run.log"); the largest sum of python working sets $(sed -E 's/.*python_sum_kb=([0-9]+).*/\1/' "$out/run.mem" | grep -E '^[0-9]+$' | sort -n | tail -n 1) kB"
    if [ "$(date +%s)" -ge "$stop" ]; then say "$tag: it is after $STOP: the readers are NOT run now"; exit 0; fi
    read -r fld levels all <<< "$("$PY" "$out/current_field.py" "$out" "$tag" 2>/dev/null)"
    if [ "$VN" = b0039 ] && [ "$all" = yes ] && [ -f "$fld" ]; then
      "$PY" "$out/raw_full_read.py" B0039 "$IN/b0039_raw_full.npy" "$fld" "$out/full_reading.json" > "$out/reader.txt" 2>&1
      grep -E 'whole volume' "$out/reader.txt" | cut -c1-330
    fi
    counts "$out" "$tag" || say "$tag did NOT end with every level"
    ;;
  *) echo "not an item: $item"; exit 1 ;;
esac
