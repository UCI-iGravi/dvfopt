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
