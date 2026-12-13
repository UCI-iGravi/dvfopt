"""Baselines of fsp_local.py for the all-speed build (CODE 4a7c5938472d, compiled path): the
outputs and the reports of 30 cases under conditions='all' (and the six on the band), written
BEFORE the threads and the compiled bookkeeping. Run from the root of the main checkout:
.venv/Scripts/python.exe <this file> [case names]   (no names = every case)
An existing baseline is never replaced. They are written, and compared, with none of the four
thread variables of the linear algebra library (fl.THREAD_VARS) set: the sums of its dense
factor, dense solve and dot products depend on its thread count, so the writer refuses to start
when one is set."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fsp_local as fl
import six_baselines as sb
import test_fsp_cells as tfc

OUT = Path('benchmarks/output/feasible_side_speed')
BAND_IN = Path('benchmarks/output/feasible_side_inputs/b0039_z0_24.npy')
ALL_LATE = Path('benchmarks/output/feasible_side_tets_night/vol_b0039_ac35/vol_b0039_ac35.npy')
SIX_LATE = Path('benchmarks/output/feasible_side_raw_full_b0039_da7605c/raw_full_b0039_da7605c.npy')


def _run(call, **extra):
    reps = []
    field = call(log=None, on_level=lambda m, _f, _w, s: reps.append([str(m), s]), **extra)
    return field, reps


def _planes(path):
    return np.ascontiguousarray(np.load(path, mmap_mode='r')[:, :24], dtype=np.float64)


def _small(make, kw):
    return lambda **extra: _run(
        lambda **k: fl.fsp_local(make(), conditions='all', **kw, **k), **extra
    )


def _slabs(**kw):
    return lambda **extra: _run(
        lambda **k: fl.fsp_slabs(sb.noise((3, 14, 9, 10), 7), 6, **k),
        mus=(0.05, 0.01),
        conditions='all',
        **kw,
        **extra,
    )


def _crop(name, **kw):
    return lambda **extra: _run(
        lambda **k: fl.fsp_local(sb.crop(name), conditions='all', **kw, **k), **extra
    )


def _band(conditions, mu, late=None):
    def case(**extra):
        kw = dict(mus=(mu,), max_newton=3, conditions=conditions)
        if late is not None:
            kw['init'] = _planes(late)
        phi = _planes(BAND_IN)
        return _run(lambda **k: fl.fsp_local(phi, **kw, **k), **extra)

    return case


CASES = {
    **{f'all_{n}': _small(make, kw) for n, (make, kw) in tfc.ALL_CASES.items()},
    'all_slabs_w1': _slabs(),
    'all_slabs_w2': _slabs(workers=2),
    **{f'all_crop_{n}': _crop(n) for n in sb.CROP_FILES},
    'all_crop_moderate_r0': _crop('moderate', refine=0),  # u[A] = the trial loop's uA
    'all_band_start': _band('all', 0.05),
    'all_band_late': _band('all', 0.0004, ALL_LATE),
    'six_band_start': _band('six', 0.05),
    'six_band_late': _band('six', 0.0004, SIX_LATE),
}
SMALL = [n for n in CASES if not n.startswith('all_crop_') and '_band_' not in n]
CROPS = [n for n in CASES if n.startswith('all_crop_')]
BAND = [n for n in CASES if '_band_' in n]


def write(name, field, reps):
    """The array and the reports under temporary names, then moved into place, JSON last."""
    tmp_npy, tmp_json = OUT / f'{name}.tmp.npy', OUT / f'{name}.tmp.json'
    np.save(tmp_npy, field)
    tmp_json.write_text(json.dumps(reps))
    os.replace(tmp_npy, OUT / f'{name}.npy')
    os.replace(tmp_json, OUT / f'{name}.json')


if __name__ == '__main__':
    assert fl.CODE == '4a7c5938472d' and fl.COMPILED, (fl.CODE, fl.COMPILED)
    set_vars = [v for v in fl.THREAD_VARS if v in os.environ]
    if set_vars:
        sys.exit(f'unset {", ".join(set_vars)}: the baselines are written without them')
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(CASES)
    for name in names:
        if (OUT / f'{name}.npy').exists() and (OUT / f'{name}.json').exists():
            print('kept   ', name, flush=True)
            continue
        t0 = time.perf_counter()
        field, reps = CASES[name]()
        write(name, field, reps)
        newton = reps[-1][1].get('newton') if reps else None
        print(f'written {name}: newton {newton}, {time.perf_counter() - t0:.1f} s', flush=True)
