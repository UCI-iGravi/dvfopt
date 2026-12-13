"""Premises of the plan's Task 8 tests, on the trial's cell element (throwaway code):
premise_all.py TRIAL_DIR S OUTDIR   with FSP_CELL=c35 (or c6) in the environment."""

import contextlib
import io
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[2])  # S: the counting scripts
sys.path.insert(0, sys.argv[1])  # the trial's folder
import cell_kernels as CK
import other_measures as om
import whole_cell as wc

out_dir = sys.argv[3]
F = CK.install()
PAT = {
    'cd_nonpos': r'central-difference Jacobian: (\d+) voxels <= 0',
    'kuhn_nonpos': r'Kuhn 6 tets[^:]*: (\d+) cells <= 0',
    'corner_cells': r'8 corner Jacobians: (\d+) cells',
    'central_cells': r'2 central tets: (\d+) cells',
    'ten_cells': r'any of the ten[^:]*: (\d+) cells',
    'fold_corner': r': (\d+) at a corner',
    'fold_inside': r', (\d+) only inside',
    'und': r'undecided: (\d+);',
}


def noise(shape, seed, sigma=0.6):
    return np.random.default_rng(seed).normal(0, sigma, shape)


def counts(field):
    p = os.path.join(out_dir, 'f.npy')
    np.save(p, field)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        om.run(p)
        wc.run(p)
    txt = buf.getvalue()
    got = {k: int(re.search(v, txt).group(1)) for k, v in PAT.items()}
    return got, float(re.search(r'smallest Bernstein coefficient ([-+0-9.]+)', txt).group(1))


def smallest(field):
    mesh = F.Mesh3(field.shape[1:])
    U = np.ascontiguousarray(field.reshape(3, -1).T)
    ids = np.arange(mesh.n_simp)
    return CK.vols_ids_into(mesh, U, ids, np.empty(mesh.n_simp)).min()


def run_all(phi, **kw):
    last, n = {}, [0]

    def rep(m, f, w, s):
        last.update(s)
        n[0] += 1

    out = F.fsp_local(phi, log=None, on_level=rep, **kw)
    return out, last, n[0]


def _dz0():
    f = noise((3, 8, 10, 9), 2)
    f[0] = 0.0
    return f


def _border():
    f, r = np.zeros((3, 8, 9, 10)), noise((3, 8, 9, 10), 17, 1.2)
    for ax in (1, 2, 3):
        for end in (0, -1):
            sl = [slice(None)] * 4
            sl[ax] = end
            f[tuple(sl)] = r[tuple(sl)]
    return f


CASES = {
    'noise': (lambda: noise((3, 10, 12, 11), 1), {}),
    'other_size': (lambda: noise((3, 7, 9, 13), 12), {}),
    'rough': (lambda: noise((3, 8, 9, 10), 13, 1.5), {}),
    'dz0': (_dz0, {}),
    'border': (_border, {}),
    'one_layer': (lambda: noise((3, 2, 9, 10), 14), {}),
    'multiscale': (lambda: noise((3, 10, 12, 11), 3), {'start': 'multiscale'}),
    'multigrid': (lambda: noise((3, 8, 10, 9), 15), {'small': 0, 'mg_min': 0}),
    'budget': (lambda: noise((3, 10, 12, 11), 16), {'budget': 0.5}),
    'snap': (lambda: noise((3, 6, 8, 7), 21), {'snap_every': 1}),
    'numpy_pair_31': (lambda: noise((3, 4, 6, 6), 31), {}),
    'numpy_pair_32': (lambda: noise((3, 4, 6, 6), 32), {}),
    'slab_field': (lambda: noise((3, 14, 9, 10), 7), {}),
    'seed3_plain': (lambda: noise((3, 10, 12, 11), 3), {}),
}
print('arm', CK.ARM, 'code', F.CODE)
for name, (make, kw) in CASES.items():
    phi = make()
    c_in, _ = counts(phi)
    t0 = time.perf_counter()
    out, last, nrep = run_all(phi, **kw)
    wall = time.perf_counter() - t0
    c, lo = counts(out)
    bad = {k: v for k, v in c.items() if v}
    print(
        f'{name:14s} {wall:5.1f}s reports {nrep:3d} newton {last.get("newton")} mg {last.get("mg")} '
        f'cg {last.get("cg")} exit {last.get("exit")} | in: kuhn {c_in["kuhn_nonpos"]} cd {c_in["cd_nonpos"]} | '
        f'out not 0: {bad or "none"} | smallest {smallest(out):+.5f} bern/6 {lo / 6:+.5f} smin {last.get("smin")} | '
        f'L2 {np.linalg.norm(out - phi):.6f} of {np.linalg.norm(phi):.3f}',
        flush=True,
    )
phi = noise((3, 8, 9, 10), 51, 0.01)
print('clean field comes back bit for bit:', np.array_equal(F.fsp_local(phi, log=None), phi))
