# Fold counts of a (3, D, H, W) field under measures other than the Kuhn 6-tet
# certificate the solver enforces: the central-difference Jacobian (the usual
# "% |J| <= 0"), the 8 corner Jacobians of every cell (forward/backward
# differences; a necessary condition for the trilinear cell map), and the two
# central tetrahedra of the two 5-tet splits (with the corners: the ten
# conditions of Liu et al., IJCV 2024, as I transcribed them, not their code).
# All determinants are scaled so that the identity gives 1. A Kuhn determinant is
# therefore 6 x the tetrahedron volume that the certificate bounds (identity 1/6):
# the certificate's 0.01 is 0.06 as a determinant, and its margin 0.0101 is 0.0606.
import sys

import numpy as np

from dvfopt.jacobian.numpy_jdet import _numpy_jdet_3d
from dvfopt.jacobian.tetrahedron_sign import (
    _TET_SIGN,
    _TET_VERTICES,
    _voxel_corner_positions,
    six_tet_min_volume_3d,
)


def det3(a, b, c):
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


EVEN = (0, 3, 5, 6)  # corners with an even number of set bits
ODD = (7, 2, 4, 1)


def cell_measures(dz, dy, dx):
    """Per cell: min Kuhn determinant, min of the 8 corner Jacobians, number of
    non-positive corner Jacobians, min of the two central tets (each divided by
    its identity value)."""
    pos = _voxel_corner_positions(dz, dy, dx)
    kuhn = None
    for t in range(6):
        i0, i1, i2, i3 = _TET_VERTICES[t]
        d = _TET_SIGN[t] * det3(pos[i1] - pos[i0], pos[i2] - pos[i0], pos[i3] - pos[i0])
        kuhn = d if kuhn is None else np.minimum(kuhn, d)
    cmin = None
    nbad = np.zeros(kuhn.shape, dtype=np.int8)
    for c in range(8):
        ez = pos[c | 4] - pos[c & ~4]
        ey = pos[c | 2] - pos[c & ~2]
        ex = pos[c | 1] - pos[c & ~1]
        d = det3(ez, ey, ex)
        nbad += d <= 0
        cmin = d if cmin is None else np.minimum(cmin, d)
    cen = None
    for quad, ident in ((EVEN, 2.0), (ODD, 2.0)):
        a, b, c, e = quad
        d = det3(pos[b] - pos[a], pos[c] - pos[a], pos[e] - pos[a]) / ident
        cen = d if cen is None else np.minimum(cen, d)
    return kuhn, cmin, nbad, cen


def selfcheck():
    rng = np.random.default_rng(0)
    z = np.zeros((4, 5, 6))
    k, c, nb, ce = cell_measures(z, z, z)
    assert np.allclose(k, 1.0) and np.allclose(c, 1.0) and np.allclose(ce, 1.0), (
        k.min(),
        c.min(),
        ce.min(),
    )
    assert nb.sum() == 0
    u = rng.normal(0, 0.6, (3, 5, 6, 7))
    k, c, nb, ce = cell_measures(u[0], u[1], u[2])
    ref = six_tet_min_volume_3d(u)  # the package's own min tet volume per cell
    assert np.allclose(k, 6.0 * ref, atol=1e-12), float(np.abs(k - 6.0 * ref).max())
    # a corner Jacobian is the forward-difference Jacobian at corner 0
    D, H, W = u.shape[1:]
    zz, yy, xx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    P = np.stack([zz + u[0], yy + u[1], xx + u[2]])
    fz = P[:, 1:, :-1, :-1] - P[:, :-1, :-1, :-1]
    fy = P[:, :-1, 1:, :-1] - P[:, :-1, :-1, :-1]
    fx = P[:, :-1, :-1, 1:] - P[:, :-1, :-1, :-1]
    fwd = det3(fz, fy, fx)
    assert (c <= fwd + 1e-12).all()
    assert (nb > 0).any() and (ce < 0).any()  # a rough random field has both kinds
    # a reflected cell is caught by every measure
    r = np.zeros((3, 3, 3, 3))
    r[2, 1, 1, 1] = 1.5  # push the centre node 1.5 along x
    k, c, nb, ce = cell_measures(r[0], r[1], r[2])
    assert k.min() < 0 and c.min() < 0
    print("self-check ok")


def measure(f, layers=12):
    """The counts and the smallest values of f, an array or memory map (3, D, H, W)."""
    _, D, H, W = f.shape
    tot = dict(
        cd_nonpos=0,
        cd_lt001=0,
        kuhn_nonpos=0,
        kuhn_lt001=0,
        corner_cells=0,
        corner_dets=0,
        central_cells=0,
        ten_cells=0,
    )
    mins = dict(cd=np.inf, kuhn=np.inf, corner=np.inf, central=np.inf)
    for z0 in range(0, D - 1, layers):
        z1 = min(z0 + layers, D - 1)  # cell layers z0 .. z1-1
        blk = np.asarray(f[:, z0 : z1 + 1], dtype=np.float64)
        k, c, nb, ce = cell_measures(blk[0], blk[1], blk[2])
        tot["kuhn_nonpos"] += int((k <= 0).sum())
        tot["kuhn_lt001"] += int((k / 6.0 < 0.01).sum())  # a volume, as the certificate
        tot["corner_cells"] += int((c <= 0).sum())
        tot["corner_dets"] += int(nb.sum(dtype=np.int64))
        tot["central_cells"] += int((ce <= 0).sum())
        tot["ten_cells"] += int(((c <= 0) | (ce <= 0)).sum())
        mins["kuhn"] = min(mins["kuhn"], float(k.min()))
        mins["corner"] = min(mins["corner"], float(c.min()))
        mins["central"] = min(mins["central"], float(ce.min()))
    step = 24
    for z0 in range(0, D, step):  # central differences, one halo plane
        a, b = max(z0 - 1, 0), min(z0 + step + 1, D)
        blk = np.asarray(f[:, a:b], dtype=np.float64)
        j = _numpy_jdet_3d(blk[0], blk[1], blk[2])[z0 - a : z0 - a + min(step, D - z0)]
        tot["cd_nonpos"] += int((j <= 0).sum())
        tot["cd_lt001"] += int((j < 0.01).sum())
        mins["cd"] = min(mins["cd"], float(j.min()))
    return tot, mins


def run(path, layers=12):
    f = np.load(path, mmap_mode="r")
    _, D, H, W = f.shape
    tot, mins = measure(f, layers)
    cells = (D - 1) * (H - 1) * (W - 1)
    print("{}  shape {}".format(path.replace("\\", "/").split("/")[-1], f.shape[1:]))
    print(
        f"  central-difference Jacobian: {tot['cd_nonpos']:d} voxels <= 0, "
        f"{tot['cd_lt001']:d} below 0.01, min {mins['cd']:+.4f} (of {D * H * W:d} voxels)"
    )
    print(
        f"  Kuhn 6 tets (the certificate): {tot['kuhn_nonpos']:d} cells <= 0, "
        f"{tot['kuhn_lt001']:d} with a volume below 0.01 (a determinant below 0.06), "
        f"min determinant {mins['kuhn']:+.5f} (of {cells:d} cells)"
    )
    print(
        f"  8 corner Jacobians: {tot['corner_cells']:d} cells with one <= 0 "
        f"({100.0 * tot['corner_cells'] / cells:.5f} %), "
        f"{tot['corner_dets']:d} determinants <= 0, min {mins['corner']:+.4f}"
    )
    print(
        f"  2 central tets: {tot['central_cells']:d} cells with one <= 0, "
        f"min {mins['central']:+.4f}"
    )
    print(
        f"  any of the ten (corners + central): {tot['ten_cells']:d} cells "
        f"({100.0 * tot['ten_cells'] / cells:.5f} %)",
        flush=True,
    )
    return tot, mins


if __name__ == "__main__":
    selfcheck()
    for p in sys.argv[1:]:
        run(p)
