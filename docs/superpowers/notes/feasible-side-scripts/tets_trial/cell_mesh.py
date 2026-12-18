# Trial of 2026-12-10 (throwaway): cell elements for the NumPy path of the scratch solver.
#
# A "kind" is a weighted sum of determinants det(Ez, Ey, Ex) of three edges of a cell, one
# along each axis (4 edges an axis, so 64 determinants a cell), divided by 6 so that the
# identity gives 1/6 as a tetrahedron's volume does. 32 of the 64 are 6 x the volume of a
# tetrahedron on the cell's corners (8 corner tetrahedra, 24 paths of three axis edges); the
# other 32 are not. Each of the 27 Bernstein coefficients of the Jacobian of the trilinear
# cell map is the plain mean of a group of them (1, 2, 4 or 8 members):
#   b[lz, ly, lx] = mean of det(Ez(cy, cx), Ey(cz, cx'), Ex(cz', cy'))
#                   over cz + cz' = lz, cy + cy' = ly, cx + cx' = lx.
# All 27 above zero proves the Jacobian positive on the whole cell.
#
# make_mesh(kinds, base) gives a class with the interface fsp_local uses of Mesh3 on the
# NumPy path (FSP_COMPILED=0): 8 vertex slots a simplex, gradients (m, 8, 3), Hessians
# (m, 24, 24). A corner a kind does not use holds, in its slot, the id of a corner it does
# use, with zero gradient and zero Hessian there: the vertex set of a simplex is exact.
import itertools

import numpy as np

# corner c of a cell sits at (z, y, x) = bits (4, 2, 1) of c; an edge is (from, to)
CORNER = np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)], dtype=np.float64)
ZE = [(2 * cy + cx, 4 + 2 * cy + cx) for cy in (0, 1) for cx in (0, 1)]  # index 2*cy + cx
YE = [(4 * cz + cx, 4 * cz + 2 + cx) for cz in (0, 1) for cx in (0, 1)]  # index 2*cz + cx
XE = [(4 * cz + 2 * cy, 4 * cz + 2 * cy + 1) for cz in (0, 1) for cy in (0, 1)]  # index 2*cz + cy


def bernstein_kinds():
    """The 27 coefficients, in the order [lz, ly, lx] (C order of a (3, 3, 3) array)."""
    kinds = []
    for lz, ly, lx in itertools.product(range(3), repeat=3):
        mem = [
            (2 * cy + cx, 2 * cz + cx2, 2 * cz2 + cy2)
            for cz, cz2, cy, cy2, cx, cx2 in itertools.product((0, 1), repeat=6)
            if cz + cz2 == lz and cy + cy2 == ly and cx + cx2 == lx
        ]
        kinds.append([(1.0 / len(mem), m) for m in mem])
    return kinds


def tet_kind(verts):
    """The kind of a tetrahedron whose three edges run along the three axes (a corner
    tetrahedron or a path): the one determinant of its edges."""
    v = set(verts)
    idx = []
    for edges in (ZE, YE, XE):
        hit = [i for i, (a, b) in enumerate(edges) if a in v and b in v]
        assert len(hit) == 1, (verts, hit)
        idx.append(hit[0])
    return [(1.0, tuple(idx))]


_KUHN = [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
KINDS = {
    'c6': [tet_kind(t) for t in _KUHN],  # the six, as cell elements: a check against the tet mesh
    'c27': bernstein_kinds(),  # the whole-cell condition
    'c33': bernstein_kinds() + [tet_kind(t) for t in _KUHN],  # ... and the six kept
    'c64': [[(1.0, m)] for m in itertools.product(range(4), repeat=3)],  # every determinant
}


def _dot3(a, b):
    return (a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]) + a[:, 1] * b[:, 1]


def make_mesh(kinds, base):
    nq = len(kinds)
    packed, slotmap = [], np.empty((nq, 8), dtype=np.int64)
    for q, mem in enumerate(kinds):
        ms, used = [], set()
        for w, (iz, iy, ix) in mem:
            trio = (ZE[iz], YE[iy], XE[ix])
            dm = np.zeros((8, 3))
            for e, (a, b) in enumerate(trio):
                dm[a, e], dm[b, e] = -1.0, 1.0
                used |= {a, b}
            ms.append((w / 6.0, trio, np.kron(dm, np.eye(3))))  # (24, 9): corners -> edges
        packed.append(ms)
        slotmap[q] = [c if c in used else min(used) for c in range(8)]

    class MeshQ:
        dim, nv, rest, s_hat = 3, 8, 1 / 6, base.s_hat
        tol, refine, hold = base.tol, base.refine, base.hold
        mg, wide, near = 0, 0.0, 0.0  # the compiled path only
        pairs = None
        _cflag = None
        n_kinds = nq

        def __init__(self, shape):
            D, H, W = shape
            self.shape, self.n = shape, D * H * W
            self.n_simp = nq * (D - 1) * (H - 1) * (W - 1)
            off = np.array(
                [((i >> 2) & 1) * H * W + ((i >> 1) & 1) * W + (i & 1) for i in range(8)]
            )
            self.kind_off = off[slotmap]  # (nq, 8): id offsets of the 8 slots of each kind

        def simplices(self, tid):
            D, H, W = self.shape
            cell, kind = np.divmod(np.asarray(tid), nq)
            cz, rem = np.divmod(cell, (H - 1) * (W - 1))
            cy, cx = np.divmod(rem, W - 1)
            return (cz * (H * W) + cy * W + cx)[:, None] + self.kind_off[kind], kind

        def touching(self, verts):
            D, H, W = self.shape
            z, rem = np.divmod(np.asarray(verts, dtype=np.int64), H * W)
            y, x = np.divmod(rem, W)
            cells = []
            for i in range(8):
                cz, cy, cx = z - ((i >> 2) & 1), y - ((i >> 1) & 1), x - (i & 1)
                ok = (cz >= 0) & (cz < D - 1) & (cy >= 0) & (cy < H - 1) & (cx >= 0) & (cx < W - 1)
                cells.append((cz[ok] * (H - 1) + cy[ok]) * (W - 1) + cx[ok])
            cells = np.unique(np.concatenate(cells))
            return (cells[:, None] * nq + np.arange(nq)[None, :]).ravel()

        def chunks(self, verts, size=500_000):
            if 2 * len(verts) > self.n:
                for a in range(0, self.n_simp, size):
                    yield np.arange(a, min(self.n_simp, a + size))
            else:
                tid = self.touching(verts)
                for a in range(0, len(tid), size):
                    yield tid[a : a + size]

        @staticmethod
        def _edge(P, pair):
            a, b = pair
            return (CORNER[b] - CORNER[a]) + (P[:, b] - P[:, a])

        def vols_grads(self, U, tv, kind, grads=True):
            m = len(kind)
            v = np.zeros(m)
            g = np.zeros((m, 8, 3)) if grads else None
            for q in np.unique(kind):
                sel = np.flatnonzero(kind == q)
                P = U[tv[sel]]  # (m_q, 8, 3); an unused slot is never read
                gq = np.zeros((sel.size, 8, 3)) if grads else None
                for c, (pz, py, px), _k in packed[q]:
                    ez, ey, ex = self._edge(P, pz), self._edge(P, py), self._edge(P, px)
                    cyx = np.cross(ey, ex)
                    v[sel] += c * _dot3(ez, cyx)
                    if grads:
                        for (a, b), ge in (
                            (pz, c * cyx), (py, c * np.cross(ex, ez)), (px, c * np.cross(ez, ey))
                        ):  # fmt: skip
                            gq[:, b] += ge
                            gq[:, a] -= ge
                if grads:
                    g[sel] = gq
            return (v, g) if grads else v

        def vols(self, U, tv, kind):
            return self.vols_grads(U, tv, kind, grads=False)

        def vols_hess(self, U, tv, kind):
            """(m, 24, 24): the determinant is cubic, so its Hessian is linear in the edges; in
            the 9 edge components it has the skew blocks of Mesh3.vols_hess."""
            m = len(kind)
            H = np.zeros((m, 24, 24))
            for q in np.unique(kind):
                sel = np.flatnonzero(kind == q)
                P = U[tv[sel]]
                z = np.zeros(sel.size)

                def skew(a, z=z):
                    return np.stack(
                        [z, -a[:, 2], a[:, 1], a[:, 2], z, -a[:, 0], -a[:, 1], a[:, 0], z], 1
                    ).reshape(-1, 3, 3)

                Hq = np.zeros((sel.size, 24, 24))
                for c, (pz, py, px), K in packed[q]:
                    s1, s2, s3 = (skew(self._edge(P, p)) for p in (pz, py, px))
                    o = np.zeros_like(s1)
                    E = np.block([[o, -c * s3, c * s2], [c * s3, o, -c * s1], [-c * s2, c * s1, o]])
                    Hq += K @ E @ K.T
                H[sel] = Hq
            return H

    return MeshQ


def selfcheck():
    """The element values are the Bernstein coefficients of whole_cell.py and the package's tet
    volumes; gradients and Hessians agree with finite differences."""
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(
        0,
        os.path.normpath(
            os.path.join(here, *['..'] * 4, 'dvfopt-fsp2d', 'docs', 'superpowers', 'notes', 'feasible-side-scripts')
        ),
    )
    from dvfopt.jacobian.tetrahedron_sign import _voxel_corner_positions, six_tet_min_volume_3d
    from whole_cell import jac_values, to_bernstein

    class Base:
        s_hat, tol, refine, hold = 0.05, 1e-3, 2, 0.1

    rng = np.random.default_rng(3)
    shape = (4, 5, 6)
    u = rng.normal(0, 0.4, (3, *shape))
    U = u.reshape(3, -1).T.copy()
    ncell = 3 * 4 * 5
    B = to_bernstein(jac_values(_voxel_corner_positions(u[0], u[1], u[2]).reshape(8, 3, -1)))
    # the 27 kinds are the 27 coefficients (x 6), in C order of [lz, ly, lx]
    mesh = make_mesh(KINDS['c27'], Base)(shape)
    assert mesh.n_simp == 27 * ncell
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    v = mesh.vols(U, tv, kind).reshape(ncell, 27)
    assert np.allclose(6.0 * v, B.reshape(27, ncell).T, atol=1e-12), np.abs(6 * v - B.reshape(27, ncell).T).max()
    assert np.allclose(mesh.vols(np.zeros_like(U), tv, kind), 1 / 6, atol=1e-15)
    # the six tets as cell elements: the package's own volumes
    m6 = make_mesh(KINDS['c6'], Base)(shape)
    tv6, k6 = m6.simplices(np.arange(m6.n_simp))
    v6 = m6.vols(U, tv6, k6).reshape(ncell, 6)
    assert np.allclose(v6.min(1), six_tet_min_volume_3d(u).ravel(), atol=1e-12)
    assert all(len(set(r)) == 4 for r in tv6.tolist())  # exactly the tet's four vertices
    # the 64: each coefficient is the mean of its group
    m64 = make_mesh(KINDS['c64'], Base)(shape)
    tv64, k64 = m64.simplices(np.arange(m64.n_simp))
    v64 = m64.vols(U, tv64, k64).reshape(ncell, 64)
    for q, mem in enumerate(KINDS['c27']):
        idx = [16 * iz + 4 * iy + ix for _w, (iz, iy, ix) in mem]
        assert np.allclose(v64[:, idx].mean(1), v[:, q], atol=1e-13)
    # gradients and Hessians against central differences, on a few elements of every kind
    for name in ('c27', 'c64'):
        mesh = make_mesh(KINDS[name], Base)(shape)
        ids = rng.choice(mesh.n_simp, 60, replace=False)
        ids = np.unique(np.concatenate([ids, np.arange(mesh.n_kinds)]))  # every kind at least once
        tv, kind = mesh.simplices(ids)
        _, g = mesh.vols_grads(U, tv, kind)
        Hs = mesh.vols_hess(U, tv, kind)
        h = 1e-5
        for r in range(len(ids)):
            # derivative with respect to the vertex in slot s: the slots that hold that vertex add up
            for s in range(8):
                vid = tv[r, s]
                same = np.flatnonzero(tv[r] == vid)
                for p in range(3):
                    Up, Um = U.copy(), U.copy()
                    Up[vid, p] += h
                    Um[vid, p] -= h
                    fd = (mesh.vols(Up, tv[r : r + 1], kind[r : r + 1]) - mesh.vols(Um, tv[r : r + 1], kind[r : r + 1]))[0] / (2 * h)
                    assert abs(fd - g[r, same, p].sum()) < 1e-8, (name, r, s, p, fd, g[r, same, p].sum())
                    gp = mesh.vols_grads(Up, tv[r : r + 1], kind[r : r + 1])[1][0]
                    gm = mesh.vols_grads(Um, tv[r : r + 1], kind[r : r + 1])[1][0]
                    fdh = ((gp - gm) / (2 * h)).ravel()  # d grad / d (vid, p): (24,)
                    assert np.abs(fdh - Hs[r][:, 3 * same + p].sum(1)).max() < 1e-7, (name, r, s, p)
        assert np.abs(Hs - Hs.transpose(0, 2, 1)).max() < 1e-14
    print('cell_mesh self-check ok')


if __name__ == '__main__':
    selfcheck()
