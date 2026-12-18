# Whole-cell test of the trilinear (Q1) cell map of a (3, D, H, W) field.
# The Jacobian determinant of the trilinear interpolant on one cell is a
# polynomial of degree 2 in each of the three cell coordinates, so it has 27
# Bernstein coefficients on the cell. All 27 > 0 proves the Jacobian positive
# on the whole cell. A coefficient at a cell corner IS the Jacobian at that
# corner, so one <= 0 proves a fold. Cells in between are bisected (de
# Casteljau) until one of the two happens on every piece or the depth runs out.
# This is the test of Zhao, Zhou, Liao (arXiv 2611.06954) in plain double
# precision, without that paper's rounding guarantees.
import sys
import time

import numpy as np
from other_measures import cell_measures, det3

from dvfopt.jacobian.tetrahedron_sign import _voxel_corner_positions

T = (0.0, 0.5, 1.0)


def _bil(E, s, t):
    """Bilinear mix of four edge vectors E[(i, j)] at (s, t)."""
    return (
        ((1 - s) * (1 - t)) * E[0, 0]
        + ((1 - s) * t) * E[0, 1]
        + (s * (1 - t)) * E[1, 0]
        + (s * t) * E[1, 1]
    )


def _edges(pos):
    # corner i sits at (z, y, x) = (i >> 2, (i >> 1) & 1, i & 1)
    Ez = {(cy, cx): pos[4 + 2 * cy + cx] - pos[2 * cy + cx] for cy in (0, 1) for cx in (0, 1)}
    Ey = {(cz, cx): pos[4 * cz + 2 + cx] - pos[4 * cz + cx] for cz in (0, 1) for cx in (0, 1)}
    Ex = {
        (cz, cy): pos[4 * cz + 2 * cy + 1] - pos[4 * cz + 2 * cy] for cz in (0, 1) for cy in (0, 1)
    }
    return Ez, Ey, Ex


def jac_at(pos, tz, ty, tx):
    """Jacobian determinant of the trilinear cell map at one point of the cell."""
    Ez, Ey, Ex = _edges(pos)
    return det3(_bil(Ez, ty, tx), _bil(Ey, tz, tx), _bil(Ex, tz, ty))


def jac_values(pos):
    """The Jacobian at the 27 points {0, 1/2, 1}^3, shape (3, 3, 3, n), indexed [tz, ty, tx]."""
    Ez, Ey, Ex = _edges(pos)
    dz = {(b, c): _bil(Ez, T[b], T[c]) for b in range(3) for c in range(3)}
    dy = {(a, c): _bil(Ey, T[a], T[c]) for a in range(3) for c in range(3)}
    dx = {(a, b): _bil(Ex, T[a], T[b]) for a in range(3) for b in range(3)}
    V = np.empty((3, 3, 3, *pos.shape[2:]))
    for a in range(3):
        for b in range(3):
            for c in range(3):
                V[a, b, c] = det3(dz[b, c], dy[a, c], dx[a, b])
    return V


def to_bernstein(V):
    """Values of a degree-2 polynomial at 0, 1/2, 1 per axis -> Bernstein coefficients."""
    B = V.copy()
    for ax in range(3):
        mid = 2.0 * np.take(B, 1, ax) - 0.5 * (np.take(B, 0, ax) + np.take(B, 2, ax))
        idx = [slice(None)] * B.ndim
        idx[ax] = 1
        B[tuple(idx)] = mid
    return B


def _split(B, ax):
    b0, b1, b2 = (np.take(B, i, ax) for i in range(3))
    m = 0.25 * (b0 + 2.0 * b1 + b2)
    return np.stack([b0, 0.5 * (b0 + b1), m], axis=ax), np.stack([m, 0.5 * (b1 + b2), b2], axis=ax)


def decide(B, depth):
    """B: (3, 3, 3, n) Bernstein coefficients. Returns boolean (folded, undecided),
    each (n,). folded: a point of the cell with Jacobian <= 0 was found.
    undecided: neither that nor a proof of positivity after `depth` bisections.
    Every other cell is proven positive."""
    n = B.shape[-1]
    folded = np.zeros(n, bool)
    owner = np.arange(n)
    for level in range(depth + 1):
        if owner.size == 0:
            break
        cor = B[::2, ::2, ::2].reshape(8, -1).min(0)
        low = B.reshape(27, -1).min(0)
        folded[owner[cor <= 0]] = True
        keep = (low <= 0) & ~folded[owner]
        B, owner = B[..., keep], owner[keep]
        if level == depth:
            break
        for ax in range(3):
            L, R = _split(B, ax)
            B = np.concatenate([L, R], axis=-1)
            owner = np.concatenate([owner, owner])
    und = np.zeros(n, bool)
    und[owner] = True
    return folded, und & ~folded


def selfcheck():
    rng = np.random.default_rng(1)
    z = np.zeros((3, 4, 5))
    pos = _voxel_corner_positions(z, z, z).reshape(8, 3, -1)
    assert np.allclose(to_bernstein(jac_values(pos)), 1.0)
    u = rng.normal(0, 0.3, (3, 5, 6, 7))
    pos = _voxel_corner_positions(u[0], u[1], u[2]).reshape(8, 3, -1)
    B = to_bernstein(jac_values(pos))
    # the corner coefficients are the corner Jacobians of the other script
    _, cmin, _, _ = cell_measures(u[0], u[1], u[2])
    assert np.allclose(B[::2, ::2, ::2].reshape(8, -1).min(0), cmin.ravel(), atol=1e-12)
    # the Bernstein form reproduces the Jacobian at arbitrary points
    for _ in range(20):
        t = rng.uniform(0, 1, 3)
        w = [np.array([(1 - s) ** 2, 2 * s * (1 - s), s**2]) for s in t]
        val = np.einsum("abcn,a,b,c->n", B, w[0], w[1], w[2])
        assert np.allclose(val, jac_at(pos, t[0], t[1], t[2]), atol=1e-10)
    # the verdicts agree with a dense sample on the dyadic grid the bisection visits
    depth = 4
    folded, und = decide(B, depth)
    g = np.linspace(0.0, 1.0, 2**depth + 1)
    smin = np.full(B.shape[-1], np.inf)
    for a in g:
        for b in g:
            for c in g:
                smin = np.minimum(smin, jac_at(pos, a, b, c))
    pos_ok = ~folded & ~und
    assert (smin[pos_ok] > 0).all()
    assert (smin[folded] <= 0).all()
    assert folded.any() and pos_ok.any(), (int(folded.sum()), int(pos_ok.sum()))
    print(
        f"self-check ok ({folded.size:d} cells: {pos_ok.sum():d} positive, "
        f"{folded.sum():d} folded, {und.sum():d} undecided at depth {depth:d})"
    )


def count(f, layers=6, depth=6):
    """The five cell counts and the smallest Bernstein coefficient of f (3, D, H, W)."""
    _, D, H, W = f.shape
    n = dict(pos0=0, pos_bis=0, fold_corner=0, fold_inside=0, und=0)
    lo = np.inf
    for z0 in range(0, D - 1, layers):
        z1 = min(z0 + layers, D - 1)
        blk = np.asarray(f[:, z0 : z1 + 1], dtype=np.float64)
        pos = _voxel_corner_positions(blk[0], blk[1], blk[2]).reshape(8, 3, -1)
        B = to_bernstein(jac_values(pos))
        cor = B[::2, ::2, ::2].reshape(8, -1).min(0)
        low = B.reshape(27, -1).min(0)
        lo = min(lo, float(low.min()))
        cand = (cor > 0) & (low <= 0)
        folded, und = decide(B[..., cand], depth)
        n["pos0"] += int((low > 0).sum())
        n["fold_corner"] += int((cor <= 0).sum())
        n["fold_inside"] += int(folded.sum())
        n["und"] += int(und.sum())
        n["pos_bis"] += int(cand.sum() - folded.sum() - und.sum())
    cells = (D - 1) * (H - 1) * (W - 1)
    assert sum(n.values()) == cells, (n, cells)
    return n, lo


def run(path, layers=6, depth=6):
    t0 = time.time()
    f = np.load(path, mmap_mode="r")
    _, D, H, W = f.shape
    n, lo = count(f, layers, depth)
    cells = (D - 1) * (H - 1) * (W - 1)
    bad = n["fold_corner"] + n["fold_inside"]
    name = path.replace("\\", "/")
    print(f"{name}  ({cells:d} cells, depth {depth:d}, {time.time() - t0:.0f} s)")
    print(
        f"  proven positive on the whole cell: {n['pos0'] + n['pos_bis']:d} "
        f"({n['pos0']:d} at once, {n['pos_bis']:d} after bisection)"
    )
    print(
        f"  folded (a point with Jacobian <= 0): {bad:d} ({100.0 * bad / cells:.5f} %): "
        f"{n['fold_corner']:d} at a corner, {n['fold_inside']:d} only inside the cell"
    )
    print(f"  undecided: {n['und']:d}; smallest Bernstein coefficient {lo:+.4f}", flush=True)
    return n, lo


if __name__ == "__main__":
    selfcheck()
    for p in sys.argv[1:]:
        run(p)
