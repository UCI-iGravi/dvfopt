# Trial of 2026-12-10, evening (throwaway): the cell element of cell_mesh.py in compiled form,
# to MEASURE what option A (all three tests: the 27 Bernstein coefficients of the cell
# Jacobian + the six + the two central tetrahedra, 35 conditions a cell) costs a Newton step.
#
# A "kind" is a weighted sum of determinants det(e1, e2, e3) of three edges of a cell (see
# cell_mesh.py). This module holds the tables of the kinds, the compiled kernels that
# fsp_tets_c.py needs of its element (values by rows / by ids / by cell, the start's halving
# loop, gradients, the refused-length filter, the curvature and its scatter into block slots)
# and install(), which puts them in place of the tetrahedron ones in the module fsp_tets_c.
# Everything else of the solver (sets, regions, step rule, linear solves, slab driver) is
# fsp_tets_c.py unchanged.
#
#   FSP_CELL = c35 (default) | c33 | c27 | c6 | c34
#     c35: the 27 coefficients + the six + the two central tetrahedra (option A)
#     c33: the 27 coefficients + the six (NumPy reference: runs_numpy/*_ac33)
#     c6 : the six as cell kinds        (check: compiled table 6 of fsp_tets_c.py)
#     c34: table 34 as cell kinds       (check: compiled table 34 of fsp_tets_c.py)
#
# The curvature term of a kind is taken member by member: the positive semi-definite part of
# w1 * weight * Hess det(e1, e2, e3) in the displacements of the member's corners, in closed
# form. For a tetrahedron this is _psd_curv of the solver. In general: with K (corners x 3)
# the incidence of the three edges, M = K^T K and TQ = K M^(-1/2) (orthonormal columns), the
# determinant is sqrt(det M) det(Y) with Y = M^(-1/2) [e1; e2; e3], and the eigenpairs of
# Hess det at Y are the ones _psd_curv lists; a mode m (3 x 3) maps to the corners as TQ m.
#
#   python cell_kernels.py        self-check (against cell_mesh.py and dense NumPy algebra)
import hashlib
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault('FSP_TETS', '6')  # the table of the tetrahedron kernels this module replaces

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from numba import njit  # noqa: E402

import fsp_tets_c as F  # noqa: E402
from fsp_tets_c import _eig3  # noqa: E402

ARM = os.environ.get('FSP_CELL', 'c35')
_F_REGIONS = F.regions  # the solver's own, for the self-check

# corner c of a cell sits at (z, y, x) = bits (4, 2, 1) of c; an edge is (from, to)
CORNER = np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)], dtype=np.float64)
ZE = [(2 * cy + cx, 4 + 2 * cy + cx) for cy in (0, 1) for cx in (0, 1)]  # edges 0..3
YE = [(4 * cz + cx, 4 * cz + 2 + cx) for cz in (0, 1) for cx in (0, 1)]  # edges 4..7
XE = [(4 * cz + 2 * cy, 4 * cz + 2 * cy + 1) for cz in (0, 1) for cy in (0, 1)]  # edges 8..11
_KUHN = [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
_CORNERS = [[c, c ^ 1, c ^ 2, c ^ 4] for c in range(8)]
_PATHS = [
    [s, s ^ a, s ^ a ^ b, s ^ 7]
    for s in (1, 2, 3)
    for a, b in ((1, 2), (1, 4), (2, 1), (2, 4), (4, 1), (4, 2))
]
_CENTRAL = [(1, 2, 4, 7), (0, 3, 5, 6)]


def _tet_kind(verts):
    """A tetrahedron whose three edges run along the three axes: the one determinant."""
    v = set(verts)
    idx = []
    for base, edges in ((0, ZE), (4, YE), (8, XE)):
        hit = [i for i, (a, b) in enumerate(edges) if a in v and b in v]
        assert len(hit) == 1, (verts, hit)
        idx.append(base + hit[0])
    return [(1.0, tuple(idx))]


def _bernstein():
    """The 27 coefficients in the order [lz, ly, lx], members in the order of cell_mesh.py."""
    kinds = []
    for lz, ly, lx in itertools.product(range(3), repeat=3):
        mem = [
            (2 * cy + cx, 4 + 2 * cz + cx2, 8 + 2 * cz2 + cy2)
            for cz, cz2, cy, cy2, cx, cx2 in itertools.product((0, 1), repeat=6)
            if cz + cz2 == lz and cy + cy2 == ly and cx + cx2 == lx
        ]
        kinds.append([(1.0 / len(mem), m) for m in mem])
    return kinds


def _make_kinds(arm):
    """(kinds, edges): a kind is a list of (weight, (e1, e2, e3)), edges by index into `edges`;
    a central tetrahedron brings its own three edges (from its first vertex) and the factor
    1 / det0 (+-1/2), as fsp_tets_c.py takes it."""
    edges = ZE + YE + XE
    kuhn = [_tet_kind(t) for t in _KUHN]

    def central():
        out = []
        for a, b, c, d in _CENTRAL:
            det0 = round(float(np.linalg.det(CORNER[[b, c, d]] - CORNER[a])))
            assert abs(det0) == 2
            n = len(edges)
            edges.extend([(a, b), (a, c), (a, d)])
            out.append([(1.0 / det0, (n, n + 1, n + 2))])
        return out

    if arm == 'c6':
        kinds = kuhn
    elif arm == 'c27':
        kinds = _bernstein()
    elif arm == 'c33':
        kinds = _bernstein() + kuhn
    elif arm == 'c35':
        kinds = _bernstein() + kuhn + central()
    elif arm == 'c34':
        kinds = kuhn + [_tet_kind(t) for t in _CORNERS + _PATHS] + central()
    else:
        raise ValueError(f'FSP_CELL={arm}: c35, c33, c27, c6 or c34')
    return kinds, edges


def _tables(kinds, edges):
    """The tables the kernels read, as one tuple T (the index of each is its place below)."""
    EDG = np.array(edges, dtype=np.int64)
    EREST = CORNER[EDG[:, 1]] - CORNER[EDG[:, 0]]
    k_ptr, m_e, m_w, m_d = [0], [], [], []
    ku_ptr, ku_c, ke_ptr, ke_e = [0], [], [0], []
    m_minv, m_tq, m_nc, m_cn, m_c = [], [], [], [], []
    slotmap = np.empty((len(kinds), 8), dtype=np.int64)
    for q, mem in enumerate(kinds):
        used, eused = set(), set()
        for w, trio in mem:
            m_e.append(trio)
            m_w.append(w / 6.0)
            m_d.append(16 * trio[0] + 4 * (trio[1] - 4) + (trio[2] - 8) if trio[0] < 12 else 64 + (trio[0] - 12) // 3)
            K8 = np.zeros((8, 3))
            for e, g in enumerate(trio):
                a, b = edges[g]
                K8[a, e] -= 1.0
                K8[b, e] += 1.0
                used |= {a, b}
                eused.add(g)
            lam, V = np.linalg.eigh(K8.T @ K8)
            minv = (V / np.sqrt(lam)) @ V.T  # M^(-1/2)
            tq8 = K8 @ minv
            cn = np.flatnonzero(np.abs(K8).sum(1) > 0)
            assert np.allclose(tq8.T @ tq8, np.eye(3), atol=1e-14) and 4 <= cn.size <= 6
            tq = np.zeros((6, 3))
            tq[: cn.size] = tq8[cn]
            cn6 = np.zeros(6, dtype=np.int64)
            cn6[: cn.size] = cn
            m_minv.append(minv)
            m_tq.append(tq)
            m_nc.append(cn.size)
            m_cn.append(cn6)
            m_c.append(w / 6.0 * np.sqrt(np.prod(lam)))
        k_ptr.append(len(m_e))
        ku_c.extend(sorted(used))
        ku_ptr.append(len(ku_c))
        ke_e.extend(sorted(eused))
        ke_ptr.append(len(ke_e))
        slotmap[q] = [c if c in used else min(used) for c in range(8)]
    i8 = lambda a: np.ascontiguousarray(np.array(a, dtype=np.int64))  # noqa: E731
    f8 = lambda a: np.ascontiguousarray(np.array(a, dtype=np.float64))  # noqa: E731
    T = (
        EDG, EREST, i8(k_ptr), i8(m_e), f8(m_w), i8(m_d),  # 0..5
        i8(ku_ptr), i8(ku_c), i8(ke_ptr), i8(ke_e),  # 6..9
        f8(m_minv), f8(m_tq), i8(m_nc), i8(m_cn), f8(m_c),  # 10..14
    )  # fmt: skip
    return T, slotmap


KINDS, EDGES = _make_kinds(ARM)
NQ = len(KINDS)
T, SLOTMAP = _tables(KINDS, EDGES)
NE = len(EDGES)
ND = 64 + (NE - 12) // 3  # determinants a cell: the 64 of the axis edges + the central ones


@njit(cache=True)
def _kval(U, v0, q, off, T):
    """The value of kind q of the cell with base vertex v0 under the displacement U:
    cell_mesh.vols, operation for operation."""
    EDG, EREST, K_PTR, M_E, M_W = T[0], T[1], T[2], T[3], T[4]
    v = 0.0
    for m in range(K_PTR[q], K_PTR[q + 1]):
        e = M_E[m, 0]
        a, b = v0 + off[EDG[e, 0]], v0 + off[EDG[e, 1]]
        z0 = EREST[e, 0] + (U[b, 0] - U[a, 0])
        z1 = EREST[e, 1] + (U[b, 1] - U[a, 1])
        z2 = EREST[e, 2] + (U[b, 2] - U[a, 2])
        e = M_E[m, 1]
        a, b = v0 + off[EDG[e, 0]], v0 + off[EDG[e, 1]]
        y0 = EREST[e, 0] + (U[b, 0] - U[a, 0])
        y1 = EREST[e, 1] + (U[b, 1] - U[a, 1])
        y2 = EREST[e, 2] + (U[b, 2] - U[a, 2])
        e = M_E[m, 2]
        a, b = v0 + off[EDG[e, 0]], v0 + off[EDG[e, 1]]
        x0 = EREST[e, 0] + (U[b, 0] - U[a, 0])
        x1 = EREST[e, 1] + (U[b, 1] - U[a, 1])
        x2 = EREST[e, 2] + (U[b, 2] - U[a, 2])
        c0 = y1 * x2 - y2 * x1
        c1 = y2 * x0 - y0 * x2
        c2 = y0 * x1 - y1 * x0
        v += M_W[m] * ((z0 * c0 + z2 * c2) + z1 * c1)
    return v


@njit(cache=True)
def _cell_vals(U, v0, off, T, E, dets, vals):
    """vals[q] = _kval for every kind of the cell at v0, bit for bit: the edges and the
    determinants are formed once for the cell (each determinant by the operations of _kval)."""
    EDG, EREST, K_PTR, M_W, M_D = T[0], T[1], T[2], T[4], T[5]
    ne = EDG.shape[0]
    for e in range(ne):
        a, b = v0 + off[EDG[e, 0]], v0 + off[EDG[e, 1]]
        E[e, 0] = EREST[e, 0] + (U[b, 0] - U[a, 0])
        E[e, 1] = EREST[e, 1] + (U[b, 1] - U[a, 1])
        E[e, 2] = EREST[e, 2] + (U[b, 2] - U[a, 2])
    for j in range(4):
        y0, y1, y2 = E[4 + j, 0], E[4 + j, 1], E[4 + j, 2]
        for k in range(4):
            x0, x1, x2 = E[8 + k, 0], E[8 + k, 1], E[8 + k, 2]
            c0 = y1 * x2 - y2 * x1
            c1 = y2 * x0 - y0 * x2
            c2 = y0 * x1 - y1 * x0
            for i in range(4):
                dets[16 * i + 4 * j + k] = (E[i, 0] * c0 + E[i, 2] * c2) + E[i, 1] * c1
    for t in range((ne - 12) // 3):
        a = 12 + 3 * t
        c0 = E[a + 1, 1] * E[a + 2, 2] - E[a + 1, 2] * E[a + 2, 1]
        c1 = E[a + 1, 2] * E[a + 2, 0] - E[a + 1, 0] * E[a + 2, 2]
        c2 = E[a + 1, 0] * E[a + 2, 1] - E[a + 1, 1] * E[a + 2, 0]
        dets[64 + t] = (E[a, 0] * c0 + E[a, 2] * c2) + E[a, 1] * c1
    for q in range(K_PTR.size - 1):
        v = 0.0
        for m in range(K_PTR[q], K_PTR[q + 1]):
            v += M_W[m] * dets[M_D[m]]
        vals[q] = v


@njit(cache=True)
def _cvals_rows(U, tv, kind, rows, out, off, koff0, T):
    """out[rows] = the values of the simplices tv[rows] of kinds kind[rows] (rows ascending).
    A run of rows that is one whole cell (its kinds 0 .. nq-1 in order) is done by _cell_vals."""
    nq = koff0.size
    E = np.empty((T[0].shape[0], 3))
    dets = np.empty(64 + (T[0].shape[0] - 12) // 3)
    vals = np.empty(nq)
    n = rows.size
    i = 0
    while i < n:
        r = rows[i]
        q = kind[r]
        v0 = tv[r, 0] - koff0[q]
        if q == 0 and i + nq <= n and rows[i + nq - 1] == r + nq - 1:
            whole = True
            for j in range(1, nq):
                if kind[r + j] != j or tv[r + j, 0] - koff0[j] != v0:
                    whole = False
                    break
            if whole:
                _cell_vals(U, v0, off, T, E, dets, vals)
                for j in range(nq):
                    out[r + j] = vals[j]
                i += nq
                continue
        out[r] = _kval(U, v0, q, off, T)
        i += 1


@njit(cache=True)
def _cvals_ids(U, ids, out, H, W, nq, off, T):
    """out[ids] = the values of the simplices with these ids (ascending); a run of ids that is
    one whole cell is done by _cell_vals."""
    hw1, w1, hw = (H - 1) * (W - 1), W - 1, H * W
    E = np.empty((T[0].shape[0], 3))
    dets = np.empty(64 + (T[0].shape[0] - 12) // 3)
    vals = np.empty(nq)
    n = ids.size
    i = 0
    while i < n:
        t = ids[i]
        cell = t // nq
        q = t - cell * nq
        cz = cell // hw1
        rem = cell - cz * hw1
        cy = rem // w1
        v0 = cz * hw + cy * W + (rem - cy * w1)
        if q == 0 and i + nq <= n and ids[i + nq - 1] == t + nq - 1:
            _cell_vals(U, v0, off, T, E, dets, vals)
            for j in range(nq):
                out[t + j] = vals[j]
            i += nq
            continue
        out[t] = _kval(U, v0, q, off, T)
        i += 1


@njit(cache=True)
def _cinflate_loop(u, d, alpha, ut, ch, s_lim, tau, D, H, W, off, T):
    """_inflate_loop of fsp_tets_c.py (the start that keeps nothing per simplex) for the kinds
    of a cell: the values at the trial point come from _cell_vals; a kind's value at u is
    formed only when its trial value is under the slack limit."""
    K_PTR, KU_PTR, KU_C = T[2], T[6], T[7]
    nq = K_PTR.size - 1
    n = u.shape[0]
    hw, row, plane = H * W, W - 1, (H - 1) * (W - 1)
    ncell = (D - 1) * plane
    mark_v = np.zeros(n, dtype=np.bool_)
    mark_c = np.zeros(ncell, dtype=np.bool_)
    cells = np.empty(min(8 * ch.size, ncell), dtype=np.int64)
    cur = ch.copy()
    nxt = np.empty(ch.size, dtype=np.int64)
    ncur = cur.size
    E = np.empty((T[0].shape[0], 3))
    dets = np.empty(64 + (T[0].shape[0] - 12) // 3)
    vals = np.empty(nq)
    while True:
        everything = 2 * ncur > n
        nc = ncell
        if not everything:
            nc = 0
            for i in range(ncur):
                v = cur[i]
                z = v // hw
                rem = v - z * hw
                y = rem // W
                x = rem - y * W
                for o in range(8):
                    cz, cy, cx = z - ((o >> 2) & 1), y - ((o >> 1) & 1), x - (o & 1)
                    if 0 <= cz < D - 1 and 0 <= cy < H - 1 and 0 <= cx < W - 1:
                        c = (cz * (H - 1) + cy) * row + cx
                        if not mark_c[c]:
                            mark_c[c] = True
                            cells[nc] = c
                            nc += 1
        nn = 0
        for i in range(nc):
            if everything:
                c = i
            else:
                c = cells[i]
                mark_c[c] = False
            cz = c // plane
            rem = c - cz * plane
            cy = rem // row
            v0 = cz * hw + cy * W + (rem - cy * row)
            _cell_vals(ut, v0, off, T, E, dets, vals)
            for q in range(nq):
                v = vals[q]
                if v - tau < s_lim:  # else it cannot object
                    lim = _kval(u, v0, q, off, T) - tau
                    if s_lim < lim:
                        lim = s_lim
                    if v - tau < lim:
                        for jj in range(KU_PTR[q], KU_PTR[q + 1]):
                            w = v0 + off[KU_C[jj]]
                            if alpha[w] > 0.0 and not mark_v[w]:
                                mark_v[w] = True
                                nxt[nn] = w
                                nn += 1
        if nn == 0:
            return
        for i in range(nn):
            w = nxt[i]
            mark_v[w] = False
            al = alpha[w] * 0.5
            if al < 1e-9:
                al = 0.0
            alpha[w] = al
            for j in range(3):
                ut[w, j] = u[w, j] + al * d[w, j]
        cur, nxt = nxt, cur
        ncur = nn


@njit(cache=True)
def _cmin_vol(U, D, H, W, off, T):
    """The smallest value of the whole mesh under U, with no array."""
    nq = T[2].size - 1
    hw, row, plane = H * W, W - 1, (H - 1) * (W - 1)
    E = np.empty((T[0].shape[0], 3))
    dets = np.empty(64 + (T[0].shape[0] - 12) // 3)
    vals = np.empty(nq)
    best = np.inf
    for c in range((D - 1) * plane):
        cz = c // plane
        rem = c - cz * plane
        cy = rem // row
        v0 = cz * hw + cy * W + (rem - cy * row)
        _cell_vals(U, v0, off, T, E, dets, vals)
        for q in range(nq):
            if vals[q] < best:
                best = vals[q]
    return best


@njit(cache=True)
def _cgrads(U, tv, kind, va, gr, off, koff0, T):
    """va[r] and gr[r] (8 x 3): the value of each simplex and its gradient with respect to the
    displacements of the 8 corners of its cell (zero on a corner the kind does not use):
    cell_mesh.vols_grads, operation for operation."""
    EDG, EREST, K_PTR, M_E, M_W = T[0], T[1], T[2], T[3], T[4]
    for r in range(tv.shape[0]):
        q = kind[r]
        v0 = tv[r, 0] - koff0[q]
        for i in range(8):
            gr[r, i, 0] = 0.0
            gr[r, i, 1] = 0.0
            gr[r, i, 2] = 0.0
        v = 0.0
        for m in range(K_PTR[q], K_PTR[q + 1]):
            c = M_W[m]
            ez, ey, ex = M_E[m, 0], M_E[m, 1], M_E[m, 2]
            a, b = v0 + off[EDG[ez, 0]], v0 + off[EDG[ez, 1]]
            z0 = EREST[ez, 0] + (U[b, 0] - U[a, 0])
            z1 = EREST[ez, 1] + (U[b, 1] - U[a, 1])
            z2 = EREST[ez, 2] + (U[b, 2] - U[a, 2])
            a, b = v0 + off[EDG[ey, 0]], v0 + off[EDG[ey, 1]]
            y0 = EREST[ey, 0] + (U[b, 0] - U[a, 0])
            y1 = EREST[ey, 1] + (U[b, 1] - U[a, 1])
            y2 = EREST[ey, 2] + (U[b, 2] - U[a, 2])
            a, b = v0 + off[EDG[ex, 0]], v0 + off[EDG[ex, 1]]
            x0 = EREST[ex, 0] + (U[b, 0] - U[a, 0])
            x1 = EREST[ex, 1] + (U[b, 1] - U[a, 1])
            x2 = EREST[ex, 2] + (U[b, 2] - U[a, 2])
            c0 = y1 * x2 - y2 * x1
            c1 = y2 * x0 - y0 * x2
            c2 = y0 * x1 - y1 * x0
            v += c * ((z0 * c0 + z2 * c2) + z1 * c1)
            ia, ib = EDG[ez, 0], EDG[ez, 1]  # d / d ez = c (ey x ex)
            gr[r, ib, 0] += c * c0
            gr[r, ib, 1] += c * c1
            gr[r, ib, 2] += c * c2
            gr[r, ia, 0] -= c * c0
            gr[r, ia, 1] -= c * c1
            gr[r, ia, 2] -= c * c2
            k0 = x1 * z2 - x2 * z1  # d / d ey = c (ex x ez)
            k1 = x2 * z0 - x0 * z2
            k2 = x0 * z1 - x1 * z0
            ia, ib = EDG[ey, 0], EDG[ey, 1]
            gr[r, ib, 0] += c * k0
            gr[r, ib, 1] += c * k1
            gr[r, ib, 2] += c * k2
            gr[r, ia, 0] -= c * k0
            gr[r, ia, 1] -= c * k1
            gr[r, ia, 2] -= c * k2
            l0 = z1 * y2 - z2 * y1  # d / d ex = c (ez x ey)
            l1 = z2 * y0 - z0 * y2
            l2 = z0 * y1 - z1 * y0
            ia, ib = EDG[ex, 0], EDG[ex, 1]
            gr[r, ib, 0] += c * l0
            gr[r, ib, 1] += c * l1
            gr[r, ib, 2] += c * l2
            gr[r, ia, 0] -= c * l0
            gr[r, ia, 1] -= c * l1
            gr[r, ia, 2] -= c * l2
        va[r] = v


@njit(cache=True)
def _d3(x, i, y, j, z, k):
    """x[i] . (y[j] cross z[k]) for (n, 3) arrays"""
    return (
        x[i, 0] * (y[j, 1] * z[k, 2] - y[j, 2] * z[k, 1])
        + x[i, 1] * (y[j, 2] * z[k, 0] - y[j, 0] * z[k, 2])
        + x[i, 2] * (y[j, 0] * z[k, 1] - y[j, 1] * z[k, 0])
    )


@njit(cache=True)
def _crefused(U0, U1, tv, kind, tlab, s_old, keep, kmax, out, off, koff0, T):
    """_refused_lengths of fsp_tets_c.py for the kinds of a cell: along the step the value of
    a kind is the weighted sum of the cubics of its members; E and Q are the largest 1-norms of
    an edge of the kind and of its change over the full step."""
    EDG, EREST, K_PTR, M_E, M_W, KE_PTR, KE_E = T[0], T[1], T[2], T[3], T[4], T[8], T[9]
    ne = EDG.shape[0]
    ee = np.empty((ne, 3))
    qq = np.empty((ne, 3))
    for i in range(tv.shape[0]):
        q = kind[i]
        v0 = tv[i, 0] - koff0[q]
        Q = 0.0
        E = 0.0
        for jj in range(KE_PTR[q], KE_PTR[q + 1]):
            e = KE_E[jj]
            a, b = v0 + off[EDG[e, 0]], v0 + off[EDG[e, 1]]
            p0 = U0[b, 0] - U0[a, 0]
            p1 = U0[b, 1] - U0[a, 1]
            p2 = U0[b, 2] - U0[a, 2]
            qq[e, 0] = (U1[b, 0] - U1[a, 0]) - p0
            qq[e, 1] = (U1[b, 1] - U1[a, 1]) - p1
            qq[e, 2] = (U1[b, 2] - U1[a, 2]) - p2
            ee[e, 0] = EREST[e, 0] + p0
            ee[e, 1] = EREST[e, 1] + p1
            ee[e, 2] = EREST[e, 2] + p2
            Q = max(Q, abs(qq[e, 0]) + abs(qq[e, 1]) + abs(qq[e, 2]))
            E = max(E, abs(ee[e, 0]) + abs(ee[e, 1]) + abs(ee[e, 2]))
        if not Q > 0.0:  # this simplex does not move (or nan)
            continue
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        for m in range(K_PTR[q], K_PTR[q + 1]):
            g = M_W[m]
            z, y, x = M_E[m, 0], M_E[m, 1], M_E[m, 2]
            c1 += g * (_d3(qq, z, ee, y, ee, x) + _d3(ee, z, qq, y, ee, x) + _d3(ee, z, ee, y, qq, x))
            c2 += g * (_d3(qq, z, qq, y, ee, x) + _d3(qq, z, ee, y, qq, x) + _d3(ee, z, qq, y, qq, x))
            c3 += g * _d3(qq, z, qq, y, qq, x)
        s0 = s_old[i]
        lim = keep * s0
        n = 0
        al = 1.0
        while n < kmax:
            m3 = E + al * Q
            if s0 + al * (c1 + al * (c2 + al * c3)) < lim - 1e-9 * (m3 * m3 * m3):
                n += 1
                al *= 0.5
            else:
                break
        r = tlab[i]
        if n > out[r]:
            out[r] = n


@njit(cache=True)
def _add_mode(lam, dm, tq, cn, nc, P, gv):
    """P += lam g g^T for the mode dm (3 x 3, in the member's Y) mapped to its corners."""
    for a in range(nc):
        for cpt in range(3):
            gv[3 * a + cpt] = tq[a, 0] * dm[0, cpt] + tq[a, 1] * dm[1, cpt] + tq[a, 2] * dm[2, cpt]
    for a in range(nc):
        ra = 3 * cn[a]
        for p in range(3):
            gi = lam * gv[3 * a + p]
            for b in range(nc):
                rb = 3 * cn[b]
                for e in range(3):
                    P[ra + p, rb + e] += gi * gv[3 * b + e]


@njit(cache=True)
def _member_psd(Y, c, tq, cn, nc, P, G, Vm, Um, A, Z, s, dm, gv):
    """P (24 x 24, the 8 corners of the cell) += the positive semi-definite part of
    c * Hess det(Y), mapped to the member's corners cn by tq: the body of _psd_curv of
    fsp_tets_c.py (see there) for a member's own Y and corner map."""
    r2 = np.sqrt(0.5)
    for i in range(3):
        for j in range(3):
            G[i, j] = Y[0, i] * Y[0, j] + Y[1, i] * Y[1, j] + Y[2, i] * Y[2, j]
    _eig3(G, Vm)
    i0 = 0
    if G[1, 1] > G[i0, i0]:
        i0 = 1
    if G[2, 2] > G[i0, i0]:
        i0 = 2
    i1, i2 = (i0 + 1) % 3, (i0 + 2) % 3
    if G[i2, i2] > G[i1, i1]:
        i1, i2 = i2, i1
    if i0 != 0 or i1 != 1:
        for row in range(3):
            x0, x1, x2 = Vm[row, i0], Vm[row, i1], Vm[row, i2]
            Vm[row, 0] = x0
            Vm[row, 1] = x1
            Vm[row, 2] = x2
    Vm[0, 2] = Vm[1, 0] * Vm[2, 1] - Vm[2, 0] * Vm[1, 1]
    Vm[1, 2] = Vm[2, 0] * Vm[0, 1] - Vm[0, 0] * Vm[2, 1]
    Vm[2, 2] = Vm[0, 0] * Vm[1, 1] - Vm[1, 0] * Vm[0, 1]
    for j in range(2):
        x0 = Y[0, 0] * Vm[0, j] + Y[0, 1] * Vm[1, j] + Y[0, 2] * Vm[2, j]
        x1 = Y[1, 0] * Vm[0, j] + Y[1, 1] * Vm[1, j] + Y[1, 2] * Vm[2, j]
        x2 = Y[2, 0] * Vm[0, j] + Y[2, 1] * Vm[1, j] + Y[2, 2] * Vm[2, j]
        if j == 1:
            dot = x0 * Um[0, 0] + x1 * Um[1, 0] + x2 * Um[2, 0]
            x0 -= dot * Um[0, 0]
            x1 -= dot * Um[1, 0]
            x2 -= dot * Um[2, 0]
        nrm = np.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        if not nrm > 0.0:  # a member of rank below 2 (its determinant is one of a mean): no term
            return
        s[j] = nrm
        Um[0, j] = x0 / nrm
        Um[1, j] = x1 / nrm
        Um[2, j] = x2 / nrm
    Um[0, 2] = Um[1, 0] * Um[2, 1] - Um[2, 0] * Um[1, 1]
    Um[1, 2] = Um[2, 0] * Um[0, 1] - Um[0, 0] * Um[2, 1]
    Um[2, 2] = Um[0, 0] * Um[1, 1] - Um[1, 0] * Um[0, 1]
    s[2] = 0.0
    for i in range(3):
        s[2] += Um[i, 2] * (Y[i, 0] * Vm[0, 2] + Y[i, 1] * Vm[1, 2] + Y[i, 2] * Vm[2, 2])
    for kk in range(3):  # the six pair modes
        i, j = (kk + 1) % 3, (kk + 2) % 3
        for sgn in (1.0, -1.0):
            lam = -sgn * s[kk] * c
            if lam <= 0.0:
                continue
            for e in range(3):
                for cpt in range(3):
                    dm[e, cpt] = r2 * (Um[e, i] * Vm[cpt, j] + sgn * Um[e, j] * Vm[cpt, i])
            _add_mode(lam, dm, tq, cn, nc, P, gv)
    A[0, 0] = 0.0  # the three diagonal modes
    A[1, 1] = 0.0
    A[2, 2] = 0.0
    A[0, 1] = s[2]
    A[1, 0] = s[2]
    A[0, 2] = s[1]
    A[2, 0] = s[1]
    A[1, 2] = s[0]
    A[2, 1] = s[0]
    _eig3(A, Z)
    for rr in range(3):
        lam = c * A[rr, rr]
        if lam <= 0.0:
            continue
        for e in range(3):
            for cpt in range(3):
                dm[e, cpt] = (
                    Z[0, rr] * Um[e, 0] * Vm[cpt, 0]
                    + Z[1, rr] * Um[e, 1] * Vm[cpt, 1]
                    + Z[2, rr] * Um[e, 2] * Vm[cpt, 2]
                )
        _add_mode(lam, dm, tq, cn, nc, P, gv)


@njit(cache=True)
def _kind_psd(U, v0, q, w, off, T, P, Y, G, Vm, Um, A, Z, s, dm, gv):
    """P (24 x 24) = the curvature term of the simplex (v0, q) with first weight w: the sum
    over its members of the positive semi-definite part of w * weight * Hess det. Only the
    blocks of the kind's corners are written (zeroed first)."""
    EDG, EREST, K_PTR, M_E = T[0], T[1], T[2], T[3]
    KU_PTR, KU_C = T[6], T[7]
    M_MINV, M_TQ, M_NC, M_CN, M_C = T[10], T[11], T[12], T[13], T[14]
    for ii in range(KU_PTR[q], KU_PTR[q + 1]):
        ri = 3 * KU_C[ii]
        for jj in range(KU_PTR[q], KU_PTR[q + 1]):
            rj = 3 * KU_C[jj]
            for p in range(3):
                for e in range(3):
                    P[ri + p, rj + e] = 0.0
    if w == 0.0:  # no first weight: no curvature
        return
    for m in range(K_PTR[q], K_PTR[q + 1]):
        for cpt in range(3):
            Y[0, cpt] = 0.0
            Y[1, cpt] = 0.0
            Y[2, cpt] = 0.0
        for j in range(3):
            e = M_E[m, j]
            a, b = v0 + off[EDG[e, 0]], v0 + off[EDG[e, 1]]
            for cpt in range(3):
                x = EREST[e, cpt] + (U[b, cpt] - U[a, cpt])
                Y[0, cpt] += M_MINV[m, 0, j] * x
                Y[1, cpt] += M_MINV[m, 1, j] * x
                Y[2, cpt] += M_MINV[m, 2, j] * x
        _member_psd(Y, w * M_C[m], M_TQ[m], M_CN[m], M_NC[m], P, G, Vm, Um, A, Z, s, dm, gv)


@njit(cache=True)
def _cassemble(U, tv, kind, lf, gr, d2, w1, slot8, Hd, cols, g, off, koff0, T):
    """For every active simplex: its curvature term (_kind_psd) plus d2 g g^T into the block
    slots of its free corners, and w1 g into the gradient (_psd_curv and _scatter of
    fsp_tets_c.py in one pass). lf: local id of a free vertex of the system, -1 otherwise."""
    KU_PTR, KU_C = T[6], T[7]
    P = np.zeros((24, 24))
    Y = np.empty((3, 3))
    G = np.empty((3, 3))
    Vm = np.empty((3, 3))
    Um = np.empty((3, 3))
    A = np.empty((3, 3))
    Z = np.empty((3, 3))
    s = np.empty(3)
    dm = np.empty((3, 3))
    gv = np.empty(18)
    for t in range(tv.shape[0]):
        q = kind[t]
        v0 = tv[t, 0] - koff0[q]
        _kind_psd(U, v0, q, w1[t], off, T, P, Y, G, Vm, Um, A, Z, s, dm, gv)
        w = d2[t]
        for ii in range(KU_PTR[q], KU_PTR[q + 1]):
            ci = KU_C[ii]
            r = lf[v0 + off[ci]]
            if r < 0:
                continue
            for p in range(3):
                g[3 * r + p] += w1[t] * gr[t, ci, p]
            for jj in range(KU_PTR[q], KU_PTR[q + 1]):
                cj = KU_C[jj]
                qv = lf[v0 + off[cj]]
                if qv < 0:
                    continue
                sl = slot8[ci, cj]
                cols[r, sl] = qv
                for p in range(3):
                    gi = w * gr[t, ci, p]
                    for e in range(3):
                        Hd[r, sl, p, e] += P[3 * ci + p, 3 * cj + e] + gi * gr[t, cj, e]


@njit(cache=True)
def _csimplices(tid, H, W, nq, kind_off, tv, kind):
    """tv[i] (8 vertex ids) and kind[i] of the simplex tid[i]: MeshC.simplices without the
    temporaries of the array arithmetic (seven arrays of 8 bytes a simplex)."""
    hw1, w1, hw = (H - 1) * (W - 1), W - 1, H * W
    for i in range(tid.size):
        t = tid[i]
        cell = t // nq
        q = t - cell * nq
        cz = cell // hw1
        rem = cell - cz * hw1
        cy = rem // w1
        v0 = cz * hw + cy * W + (rem - cy * w1)
        kind[i] = q
        for j in range(8):
            tv[i, j] = v0 + kind_off[q, j]


@njit(cache=True)
def _uf_tv(tv, la, nA, vlab, tlab):
    """_uf_labels of fsp_tets_c.py read straight from the vertex table: la[v] is the local id
    of a moving vertex (-1: it does not move). The same unions in the same order, so the same
    labels; tlab[i] is the label of simplex i (of the last moving vertex when none of its
    vertices moves, as regions has it). Returns the number of components."""
    parent = np.arange(nA)
    nv = tv.shape[1]
    for i in range(tv.shape[0]):
        r = -1
        for j in range(nv):
            t = la[tv[i, j]]
            if t > r:
                r = t
        tlab[i] = r
        if r < 0:
            continue
        for j in range(nv):
            t = la[tv[i, j]]
            if t < 0 or t == r:
                continue
            a = t
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            b = r
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a != b:
                parent[max(a, b)] = min(a, b)
    num = np.full(nA, -1, dtype=np.int32)
    count = 0
    for v in range(nA):
        a = v
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        if num[a] < 0:
            num[a] = count
            count += 1
        vlab[v] = num[a]
    for i in range(tv.shape[0]):
        r = tlab[i]
        tlab[i] = vlab[r] if r >= 0 else vlab[nA - 1]
    return count


def _off(H, W):
    return np.array([((i >> 2) & 1) * H * W + ((i >> 1) & 1) * W + (i & 1) for i in range(8)], dtype=np.int64)


_LAST = {}  # the mesh of the running fsp_local (one a process at a time): for the wrappers below


class MeshC:
    """The interface fsp_tets_c.fsp_local uses of Mesh3 on its compiled 3D path, for the kinds
    of a cell: 8 vertex slots a simplex (a corner a kind does not use holds, in its slot, the
    id of a corner it does use, with zero gradient there), simplex id = cell * NQ + kind."""

    dim, nv, rest = 3, 8, 1 / 6
    s_hat, tol, refine, hold = F.Mesh3.s_hat, F.Mesh3.tol, F.Mesh3.refine, F.Mesh3.hold
    mg, wide, near = F.Mesh3.mg, 0.0, F.Mesh3.near
    pairs = None
    tet_off = None  # the tetrahedron table is not used
    _cflag = None

    def __init__(self, shape):
        D, H, W = shape
        assert H >= 3 and W >= 3, 'the 27 block slots need three vertices along y and x'
        assert D * H * W < 2**31 and NQ < 128  # the vertex table holds 32-bit ids, 8-bit kinds
        self.shape, self.n = shape, D * H * W
        self.n_simp = NQ * (D - 1) * (H - 1) * (W - 1)
        self.off = _off(H, W)
        self.kind_off = self.off[SLOTMAP]  # (NQ, 8)
        self.koff0 = np.ascontiguousarray(self.kind_off[:, 0])
        d = (self.off[None, :] - self.off[:, None]).ravel()  # id of corner j less corner i
        self.slot_off = np.unique(d)
        assert self.slot_off.size == 27
        self.slot8 = np.searchsorted(self.slot_off, d).reshape(8, 8)
        _LAST['mesh'] = self

    def simplices(self, tid):
        """(m, 8) vertex ids (32 bits) and (m,) kinds (8 bits) of the simplices with these ids."""
        tid = np.ascontiguousarray(tid, dtype=np.int64)
        tv = np.empty((tid.size, 8), dtype=np.int32)
        kind = np.empty(tid.size, dtype=np.int8)
        _csimplices(tid, self.shape[1], self.shape[2], NQ, self.kind_off, tv, kind)
        return tv, kind

    def touching(self, verts):
        D, H, W = self.shape
        z, rem = np.divmod(np.asarray(verts, dtype=np.int64), H * W)
        y, x = np.divmod(rem, W)
        cells = []
        for i in range(8):
            cz, cy, cx = z - ((i >> 2) & 1), y - ((i >> 1) & 1), x - (i & 1)
            ok = (cz >= 0) & (cz < D - 1) & (cy >= 0) & (cy < H - 1) & (cx >= 0) & (cx < W - 1)
            cells.append((cz[ok] * (H - 1) + cy[ok]) * (W - 1) + cx[ok])
        flag = self._cflag
        if flag is None:
            flag = self._cflag = np.zeros((D - 1) * (H - 1) * (W - 1), dtype=bool)
        flag[np.concatenate(cells)] = True
        cells = np.flatnonzero(flag)
        flag[cells] = False
        return (cells[:, None] * NQ + np.arange(NQ)[None, :]).ravel()

    def vols_grads(self, U, tv, kind):
        va = np.empty(tv.shape[0])
        gr = np.empty((tv.shape[0], 8, 3))
        _cgrads(U, tv, kind, va, gr, self.off, self.koff0, T)
        return va, gr

    def vols(self, U, tv, kind):
        return vols_into(self, U, tv, kind, np.empty(tv.shape[0]))


def vols_into(mesh, U, tv, kind, out, rows=None, chunk=None):
    rows = np.arange(tv.shape[0]) if rows is None else rows
    _cvals_rows(U, tv, kind, rows, out, mesh.off, mesh.koff0, T)
    return out


def vols_ids_into(mesh, U, ids, out):
    _cvals_ids(U, ids, out, mesh.shape[1], mesh.shape[2], NQ, mesh.off, T)
    return out


def regions(n, A, tv_m):
    """regions of fsp_tets_c.py without the table of local ids (4 bytes a vertex slot)."""
    assert A.size < 2**31
    la = np.full(n, -1, dtype=np.int32)
    la[A] = np.arange(A.size, dtype=np.int32)
    vlab = np.empty(A.size, dtype=np.int32)
    tlab = np.empty(tv_m.shape[0], dtype=np.int32)
    ncomp = _uf_tv(tv_m, la, A.size, vlab, tlab)
    return ncomp, vlab, tlab


def _inflate_loop(u, d, alpha, ut, ch, s_lim, tau, D, H, W, _tet_off, _edge0, _sign):
    _cinflate_loop(u, d, alpha, ut, ch, s_lim, tau, D, H, W, _off(H, W), T)


def _min_vol(U, D, H, W, _tet_off, _edge0, _sign):
    return _cmin_vol(U, D, H, W, _off(H, W), T)


def _refused_lengths(U0, U1, tv, kind, tlab, s_old, keep, kmax, _edge0, _sign, out):
    mesh = _LAST['mesh']
    _crefused(U0, U1, tv, kind, tlab, s_old, keep, kmax, out, mesh.off, mesh.koff0, T)


def assemble_slots(mesh, u, tv, kind, gr, w1, d2, Fv, rF):
    """assemble_slots of fsp_tets_c.py for the kinds of a cell (27 block slots a vertex)."""
    lf = np.full(mesh.n, -1, dtype=np.int64)
    lf[Fv] = np.arange(Fv.size)
    ns = mesh.slot_off.size
    Hd = np.zeros((Fv.size, ns, 3, 3))
    cols = np.full((Fv.size, ns), -1, dtype=np.int64)
    cols[:, ns // 2] = np.arange(Fv.size)
    Hd[:, ns // 2, 0, 0] = Hd[:, ns // 2, 1, 1] = Hd[:, ns // 2, 2, 2] = 1.0
    g = rF.ravel().copy()
    _cassemble(u, tv, kind, lf, gr, d2, w1, mesh.slot8, Hd, cols, g, mesh.off, mesh.koff0, T)
    return Hd, cols, g


def complete_near_wall(Hd, cols, b, x, Fv, tv, gr, sa, near):
    """complete_near_wall of fsp_tets_c.py with the number of vertex slots read from tv (a
    slot that repeats a corner's id carries a zero gradient and adds nothing)."""
    K = np.flatnonzero(sa < near)
    if K.size > F.NEAR_ROWS:
        K = np.sort(K[np.argsort(sa[K], kind='stable')[: F.NEAR_ROWS]])
    lf = np.searchsorted(Fv, tv[K])
    lf[lf == Fv.size] = 0
    unk = Fv[lf] == tv[K]
    keep = unk.any(1)
    K, lf, unk = K[keep], lf[keep], unk[keep]
    if K.size == 0:
        return x
    one = unk.ravel()
    rows, cc = np.repeat(np.arange(K.size), tv.shape[1])[one], lf.ravel()[one]
    Z = sp.csr_matrix(
        (gr[K].reshape(-1, 3)[one].ravel(), (np.repeat(rows, 3), (3 * cc[:, None] + np.arange(3)).ravel())),
        shape=(K.size, 3 * Fv.size),
    )
    R = np.unique(cc)
    cR = cols[R]
    ri, si = np.nonzero(cR >= 0)
    HR = sp.bsr_matrix(
        (Hd[R[ri], si], cR[ri, si], np.concatenate(([0], np.cumsum(np.bincount(ri, minlength=R.size))))),
        shape=(3 * R.size, 3 * Fv.size),
    ).tocsr()
    iR = (3 * R[:, None] + np.arange(3)).ravel()
    ZR = Z[:, iR]
    M = (ZR @ (HR @ Z.T)).toarray()
    rz = ZR @ (b[iR] - HR @ x)
    sc = 1.0 / np.sqrt(np.maximum(np.diag(M), 1e-300))
    try:
        y = sc * np.linalg.lstsq(M * sc[:, None] * sc[None, :], sc * rz, rcond=None)[0]
    except np.linalg.LinAlgError as err:
        print(f'   near: the dense solve failed ({err}): the direction as the solve left it', file=sys.stderr, flush=True)
        return x
    return x + Z.T @ y


def install():
    """Puts the cell element in place of the tetrahedron in the module fsp_tets_c (F): its
    fsp_local, slab driver and main() then run on the kinds of FSP_CELL. A worker of a spawn
    pool imports the main script again, so a main script that calls this at import has the
    same element in its workers."""
    assert F.COMPILED, 'the cell kernels are the compiled path'
    if getattr(F, 'CELL', None) == ARM:
        return F
    F.CELL = ARM
    F.Mesh3 = MeshC
    F.vols_into, F.vols_ids_into = vols_into, vols_ids_into
    F._inflate_loop, F._min_vol, F._refused_lengths = _inflate_loop, _min_vol, _refused_lengths
    F.assemble_slots, F.complete_near_wall, F.regions = assemble_slots, complete_near_wall, regions
    with open(os.path.join(HERE, 'cell_kernels.py'), 'rb') as fh:
        own = hashlib.sha256(fh.read().replace(b'\r\n', b'\n')).hexdigest()[:6]
    F.CODE = f'{F.CODE}+{ARM}.{own}'
    return F


def selfcheck():
    """Values, gradients, curvature and assembly against cell_mesh.py and dense NumPy algebra;
    the refused-length filter against direct evaluation."""
    import cell_mesh as C

    class Base:
        s_hat, tol, refine, hold = 0.05, 1e-3, 2, 0.1

    rng = np.random.default_rng(11)
    shape = (4, 5, 6)
    u = rng.normal(0, 0.25, (3, *shape))
    U = u.reshape(3, -1).T.copy()
    # the same kinds in cell_mesh.py's own form (edges by list and local index)
    if (NE - 12) // 3:
        for a, b, c, d in _CENTRAL:
            C.ZE.append((a, b))
            C.YE.append((a, c))
            C.XE.append((a, d))
    ck = []
    for mem in KINDS:
        ck.append(
            [
                (w, (g1, g2 - 4, g3 - 8) if g1 < 12 else (4 + (g1 - 12) // 3,) * 3)
                for w, (g1, g2, g3) in mem
            ]
        )
    ref = C.make_mesh(ck, Base)(shape)
    mesh = MeshC(shape)
    assert mesh.n_simp == ref.n_simp and (mesh.kind_off == ref.kind_off).all()
    ids = np.arange(mesh.n_simp)
    tv, kind = mesh.simplices(ids)
    tvr, kr = ref.simplices(ids)
    assert tv.dtype == np.int32 and kind.dtype == np.int8 and (tv == tvr).all() and (kind == kr).all()
    # regions: the labels of fsp_tets_c.regions (its own union-find over the table of local ids)
    A = np.sort(rng.choice(mesh.n, mesh.n // 5, replace=False))
    sub = np.sort(rng.choice(ids.size, ids.size // 6, replace=False))
    n1, vl1, tl1 = regions(mesh.n, A, tv[sub])
    n0, vl0, tl0 = _F_REGIONS(mesh.n, A, tvr[sub])
    assert n1 == n0 and (vl1 == vl0).all() and (tl1 == tl0).all() and n1 > 1
    v_ref, g_ref = ref.vols_grads(U, tv, kind)
    # values: by rows (whole cells and single rows), by ids, by gradients kernel; all the same bits
    v1 = vols_into(mesh, U, tv, kind, np.empty(ids.size))
    some = np.sort(rng.choice(ids.size, ids.size // 3, replace=False))
    v2 = np.full(ids.size, np.nan)
    vols_into(mesh, U, tv, kind, v2, rows=some)
    v3 = vols_ids_into(mesh, U, ids, np.empty(ids.size))
    v4 = np.full(ids.size, np.nan)
    vols_ids_into(mesh, U, some, v4)
    va, gr = mesh.vols_grads(U, tv, kind)
    assert np.abs(v1 - v_ref).max() < 1e-14, np.abs(v1 - v_ref).max()
    assert (v1 == v3).all() and (v1 == va).all() and (v2[some] == v1[some]).all() and (v4[some] == v1[some]).all()
    assert np.isnan(np.delete(v2, some)).all() and np.isnan(np.delete(v4, some)).all()
    assert np.abs(gr - g_ref).max() < 1e-14, np.abs(gr - g_ref).max()
    assert abs(_min_vol(U, *shape, None, None, None) - v1.min()) == 0.0
    assert np.allclose(vols_into(mesh, np.zeros_like(U), tv, kind, np.empty(ids.size)), 1 / 6, atol=1e-15)
    print(f'  values and gradients ok ({ARM}: {NQ} kinds, {T[4].size} members, {NE} edges); values min {v1.min():+.3f}')

    # curvature: P of _kind_psd against the eigen-decomposition of each member's Hessian in the
    # 24 corner components
    def member_hess(v0, w, trio):
        E = [CORNER[b] - CORNER[a] + (U[v0 + mesh.off[b]] - U[v0 + mesh.off[a]]) for a, b in (EDGES[g] for g in trio)]

        def skew(a):
            return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

        s1, s2, s3 = skew(E[0]), skew(E[1]), skew(E[2])
        o = np.zeros((3, 3))
        c = w / 6.0
        He = np.block([[o, -c * s3, c * s2], [c * s3, o, -c * s1], [-c * s2, c * s1, o]])
        dm = np.zeros((8, 3))
        for e, g in enumerate(trio):
            a, b = EDGES[g]
            dm[a, e] -= 1.0
            dm[b, e] += 1.0
        K = np.kron(dm, np.eye(3))
        return K @ He @ K.T

    work = [np.empty((3, 3)) for _ in range(6)] + [np.empty(3), np.empty((3, 3)), np.empty(18)]
    P = np.zeros((24, 24))
    worst = 0.0
    rows = np.unique(np.concatenate([rng.choice(ids.size, min(400, ids.size), replace=False), np.arange(NQ)]))
    for r in rows:
        q = kind[r]
        v0 = tv[r, 0] - mesh.koff0[q]
        for w1 in (-0.7, 0.4):
            _kind_psd(U, v0, q, w1, mesh.off, T, P, *work)
            Pr = np.zeros((24, 24))
            for w, trio in KINDS[q]:
                lam, Q = np.linalg.eigh(w1 * member_hess(v0, w, trio))
                Pr += (Q * np.maximum(lam, 0.0)) @ Q.T
            used = np.zeros(24, dtype=bool)
            for c in T[7][T[6][q] : T[6][q + 1]]:
                used[3 * c : 3 * c + 3] = True
            assert np.abs(Pr[~used]).max(initial=0.0) < 1e-13 and np.abs(Pr[:, ~used]).max(initial=0.0) < 1e-13
            worst = max(worst, np.abs(P[np.ix_(used, used)] - Pr[np.ix_(used, used)]).max())
    assert worst < 1e-12, worst
    print(f'  curvature ok: member-wise closed form against eigh, worst difference {worst:.1e}')

    # assembly against dense algebra, on a random subset of rows as the active set
    act = np.sort(rng.choice(ids.size, ids.size // 4, replace=False))
    tva, ka = tv[act], kind[act]
    vaa, gra = mesh.vols_grads(U, tva, ka)
    w1 = -rng.uniform(0.1, 1.0, act.size)
    w1[::7] = 0.0  # simplices without a first weight
    d2 = rng.uniform(0.1, 1.0, act.size)
    Fv = np.sort(rng.choice(mesh.n, mesh.n // 2, replace=False))
    rF = rng.normal(0, 1, (Fv.size, 3))
    Hd, cols, g = assemble_slots(mesh, U, tva, ka, gra, w1, d2, Fv, rF)
    lf = np.full(mesh.n, -1)
    lf[Fv] = np.arange(Fv.size)
    Hr = np.eye(3 * Fv.size)
    gref = rF.ravel().copy()
    for t in range(act.size):
        q = ka[t]
        v0 = tva[t, 0] - mesh.koff0[q]
        Pr = np.zeros((24, 24))
        for w, trio in KINDS[q]:
            lam, Q = np.linalg.eigh(w1[t] * member_hess(v0, w, trio))
            Pr += (Q * np.maximum(lam, 0.0)) @ Q.T
        gt = gra[t].ravel()
        El = Pr + d2[t] * np.outer(gt, gt)
        loc = lf[v0 + mesh.off]
        idx = (3 * loc[:, None] + np.arange(3)).ravel()
        ok = np.repeat(loc >= 0, 3)
        Hr[np.ix_(idx[ok], idx[ok])] += El[np.ix_(ok, ok)]
        gref[idx[ok]] += w1[t] * gt[ok]
    Hc = np.zeros_like(Hr)
    rr, ss = np.nonzero(cols >= 0)
    for r, s in zip(rr, ss):
        Hc[3 * r : 3 * r + 3, 3 * cols[r, s] : 3 * cols[r, s] + 3] += Hd[r, s]
    assert np.abs(Hc - Hr).max() < 1e-11, np.abs(Hc - Hr).max()
    assert np.abs(g - gref).max() < 1e-12, np.abs(g - gref).max()
    assert np.linalg.eigvalsh(Hc).min() > 0.99
    # the column of a slot is the row vertex plus the slot's id offset
    assert (Fv[cols[rr, ss]] - Fv[rr] == mesh.slot_off[ss]).all()
    print(f'  assembly ok: {act.size} simplices into {Fv.size} block rows, worst difference {np.abs(Hc - Hr).max():.1e}')

    # the refused-length filter against direct evaluation along the step
    U1 = U + rng.normal(0, 0.5, U.shape) * (rng.random((U.shape[0], 1)) < 0.6)
    s_old = v1 - F.TAU
    okrow = np.flatnonzero(s_old > 0)
    tlab = np.arange(okrow.size, dtype=np.int32)  # every simplex its own region
    out = np.zeros(okrow.size, dtype=np.int64)
    _crefused(U, U1, tv[okrow], kind[okrow], tlab, s_old[okrow], F.KEEP, F.SKIP_MAX, out, mesh.off, mesh.koff0, T)
    n_dir = np.zeros(okrow.size, dtype=np.int64)
    live = np.ones(okrow.size, dtype=bool)
    al = 1.0
    for _ in range(F.SKIP_MAX):
        vt = vols_into(mesh, U + al * (U1 - U), tv[okrow], kind[okrow], np.empty(okrow.size))
        live &= vt - F.TAU < F.KEEP * s_old[okrow] - 1e-5  # refused with room to spare
        n_dir += live
        al *= 0.5
    # the filter never counts a length the direct kernel accepts, and misses none by more than the margins
    assert (out >= n_dir).all(), int((out < n_dir).sum())
    al = 1.0
    live = np.ones(okrow.size, dtype=bool)
    n_all = np.zeros(okrow.size, dtype=np.int64)
    for _ in range(F.SKIP_MAX):
        vt = vols_into(mesh, U + al * (U1 - U), tv[okrow], kind[okrow], np.empty(okrow.size))
        live &= ~(vt - F.TAU >= F.KEEP * s_old[okrow])  # refused at all
        n_all += live
        al *= 0.5
    assert (out <= n_all).all(), int((out > n_all).sum())
    print(f'  refused lengths ok: {int((out > 0).sum())} of {okrow.size} simplices refuse a length, up to {int(out.max())}')
    print(f'cell_kernels self-check ok ({ARM})')


if __name__ == '__main__':
    selfcheck()
