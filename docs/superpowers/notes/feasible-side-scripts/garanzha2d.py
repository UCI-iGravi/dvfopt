# SPDX-License-Identifier: AGPL-3.0-only
"""Vectorized transcription of the 2D listing of Garanzha et al. (SIGGRAPH 2021),
python/untangle.py of ssloy/invertible-maps at b3f2048. Same energy, same
gradient, same outer loop; no Python loop over quads.

Licence: this file is a modified version of python/untangle.py from
https://github.com/ssloy/invertible-maps (commit b3f2048), which is distributed
under the GNU Affero General Public License, version 3. This file is distributed
under that same licence; the rest of this repository is not. A copy of the
licence is in LICENSE-AGPL-3.0.txt beside this file.

Changes from the original (first written 2026-11-17): the Python loops over
quads are replaced by NumPy array operations; the field is packed from and
unpacked to the (2, H, W) [dy, dx] arrays used here, with a choice of units; the
boundary ring is locked inside the gradient; the outer loop takes a time cap and
returns a record of the run; `min_det` and `run_listing` (which executes the
original file, unmodified, for the parity tests) are added. The original file is
not stored in this repository.
"""

import sys
import time
import types
import warnings

import numpy as np
from scipy.optimize import fmin_l_bfgs_b

# quadratures for every quad corner, rows = quad vertex, columns = (d/du, d/dv)
Q = np.array(
    [
        [[-1, -1], [1, 0], [0, 0], [0, 1]],
        [[-1, 0], [1, -1], [0, 1], [0, 0]],
        [[0, 0], [0, -1], [1, 1], [-1, 0]],
        [[0, -1], [0, 0], [1, 0], [-1, 1]],
    ],
    dtype=float,
)


def pack(phi2, units='listing'):
    """phi2 (2,H,W) [dy,dx] -> U = [x..., y...] (vertex id x + y*W), and the scale s."""
    _, H, W = phi2.shape
    s = float(max(H, W)) if units == 'listing' else 1.0
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    return np.concatenate([((xx + phi2[1]) / s).ravel(), ((yy + phi2[0]) / s).ravel()]), s


def unpack(U, shape, s):
    H, W = shape
    n = H * W
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    return np.stack([U[n:].reshape(H, W) * s - yy, U[:n].reshape(H, W) * s - xx])


def _quad_ids(shape):
    H, W = shape
    v = (np.arange(H - 1)[:, None] * W + np.arange(W - 1)[None, :]).ravel()
    return np.stack([v, v + 1, v + 1 + W, v + W], axis=1)  # (nq, 4)


def _jac(U, ids, n, qc):
    P = np.stack([U[ids], U[ids + n]], axis=1)  # (nq, 2, 4)
    return np.einsum('qak,kb->qab', P, Q[qc])  # (nq, 2, 2)


def _det(J):
    return J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]


def min_det(U, shape):
    ids, n = _quad_ids(shape), shape[0] * shape[1]
    return float(min(_det(_jac(U, ids, n, qc)).min() for qc in range(4)))


def energy(U, shape, eps, locked=True):
    """The listing's energy and gradient over all quad corners."""
    H, W = shape
    n = H * W
    ids = _quad_ids(shape)
    F, G = 0.0, np.zeros(2 * n)
    for qc in range(4):
        J = _jac(U, ids, n, qc)
        det = _det(J)
        r = np.sqrt(eps**2 + det**2)
        chi = det / 2 + r / 2
        chip = 0.5 + det / (2 * r)
        f = (J**2).sum(axis=(1, 2)) / chi
        F += f.sum()
        adj = np.stack(
            [
                np.stack([J[:, 1, 1], -J[:, 1, 0]], axis=1),
                np.stack([-J[:, 0, 1], J[:, 0, 0]], axis=1),
            ],
            axis=1,
        )
        dfdj = (2 * J - adj * (f * chip)[:, None, None]) / chi[:, None, None]
        dfdu = np.einsum('kb,qab->qka', Q[qc], dfdj)  # (nq, 4, 2): Q * dfdj^T
        G[:n] += np.bincount(ids.ravel(), dfdu[:, :, 0].ravel(), minlength=n)
        G[n:] += np.bincount(ids.ravel(), dfdu[:, :, 1].ravel(), minlength=n)
    if locked:
        ring = np.ones(shape, dtype=bool)
        ring[1:-1, 1:-1] = False
        ring = ring.ravel()
        G[:n][ring] = 0.0
        G[n:][ring] = 0.0
    return float(F), G


class _Cap(Exception):
    pass


def untangle_vec(phi2, units='listing', cap_s=None):
    """The listing's loop: ten outer L-BFGS runs, eps from the current min det."""
    t0 = time.perf_counter()
    shape = phi2.shape[1:]
    x, s = pack(phi2, units)
    rec = {'funcalls': [], 'outers_done': 0, 'mindet': min_det(x, shape), 'hit_cap': False}

    def over():
        return cap_s is not None and time.perf_counter() - t0 > cap_s

    for _ in range(10):
        if over():
            rec['hit_cap'] = True
            break
        eps = np.sqrt(1e-6**2 + 0.04 * min(min_det(x, shape), 0) ** 2)

        def fun(U, eps=eps):
            if over():
                raise _Cap
            return energy(U, shape, eps)

        try:
            x, _, info = fmin_l_bfgs_b(fun, x, factr=1e12)
        except _Cap:
            rec['hit_cap'] = True
            break
        rec['funcalls'].append(info['funcalls'])
        rec['outers_done'] += 1
        rec['mindet'] = min_det(x, shape)
    rec['own_success'] = rec['mindet'] > 0
    rec['wall_s'] = time.perf_counter() - t0
    return (phi2.copy() if rec['outers_done'] == 0 else unpack(x, shape, s)), rec


def run_listing(phi2, ref_path):
    """Execute the published file, unmodified, on our grid via a stand-in `mesh` module."""
    _, H, W = phi2.shape
    x0, s = pack(phi2, 'listing')

    class Mesh:
        def __init__(self, test_case):
            self.nverts = H * W
            self.quads = [
                [i + j * W, i + 1 + j * W, i + 1 + (j + 1) * W, i + (j + 1) * W]
                for j in range(H - 1)
                for i in range(W - 1)
            ]
            self.boundary = [
                i == 0 or i == W - 1 or j == 0 or j == H - 1 for j in range(H) for i in range(W)
            ]
            self.x = x0.copy()

        def __str__(self):
            return ''

        def show(self):
            pass

    stand_in = types.ModuleType('mesh')
    stand_in.Mesh = Mesh
    missing = object()
    prev = sys.modules.get('mesh', missing)
    sys.modules['mesh'] = stand_in
    ns = {'__name__': '__listing__'}
    try:
        with open(ref_path, encoding='utf-8') as fh:
            text = fh.read()
        with warnings.catch_warnings():  # the listing uses np.matrix
            warnings.simplefilter('ignore', PendingDeprecationWarning)
            exec(compile(text, str(ref_path), 'exec'), ns)
    finally:
        if prev is missing:
            sys.modules.pop('mesh', None)
        else:
            sys.modules['mesh'] = prev
    return unpack(ns['mesh'].x, (H, W), s), ns
