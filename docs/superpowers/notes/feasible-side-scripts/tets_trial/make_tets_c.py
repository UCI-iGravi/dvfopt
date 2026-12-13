"""Build fsp_tets_c.py from fsp_tets_b.py (throwaway trial code, 2026-12-10, evening).

Two changes, both for a whole volume with more than six tetrahedra a cell:
1. arm 34 = the six + the 8 corner tetrahedra + the 18 other Kuhn tetrahedra + the 2 central
   ones (all the tetrahedra tried so far in one table; 27 block slots a vertex, as arm 32).
2. the compiled start keeps nothing per tetrahedron. fsp_tets_b.py holds two float64 per
   tetrahedron of the whole field during the start (vol and its trial copy): 2 x 3.7 GB with
   six a cell on a 528 x 320 x 456 volume, 2 x 9.8 GB with 16, 2 x 20.8 GB with 34. Here a
   tetrahedron's value at the start of the pass is computed again from u when it is needed
   (only when the trial value is under the start's slack limit), and vol is filled once after
   the start, and only when levels follow. The limit a tetrahedron is held to is then its value
   at u itself and not the trial value stored by the pass before, which differ at rounding
   level where a vertex made its full step (u is set to the input there, the trial was
   u + (input - u)). So outputs are NOT bit for bit those of fsp_tets_b.py; check_tets_c.py
   says how far they are.

usage: python make_tets_c.py   (in the run folder; writes fsp_tets_c.py)
"""

src = open('fsp_tets_b.py', 'rb').read().decode('ascii')
nl = '\r\n' if '\r\n' in src else '\n'


def swap(old, new, count=1):
    global src
    old, new = old.replace('\n', nl), new.replace('\n', nl)
    assert src.count(old) == count, (src.count(old), old[:60])
    src = src.replace(old, new)


swap(
    "        '32': _KUHN + _CORNERS + _PATHS,\n",
    "        '32': _KUHN + _CORNERS + _PATHS,\n        '34': _KUHN + _CORNERS + _PATHS + _CENTRAL,\n",
)
swap("NK - 2 * (ARM == '16')", "NK - 2 * (ARM in ('16', '34'))")
swap('{6: 15, 14: 21, 16: 21, 32: 27}[NK]', '{6: 15, 14: 21, 16: 21, 32: 27, 34: 27}[NK]')

# the start's kernel: no array per tetrahedron
swap(
    '    def _inflate_loop(u, d, alpha, ut, vol, v_try, ch, s_lim, tau, D, H, W, tet_off, edge0, sign):\n',
    '    def _inflate_loop(u, d, alpha, ut, ch, s_lim, tau, D, H, W, tet_off, edge0, sign):\n',
)
swap(
    """                    v = _tet_vol(ut, a, b, cc, dd, k, edge0, sign)
                    v_try[t] = v
                    lim = vol[t] - tau
                    if s_lim < lim:
                        lim = s_lim
                    if v - tau < lim:
                        for w in (a, b, cc, dd):
                            if alpha[w] > 0.0 and not mark_v[w]:
                                mark_v[w] = True
                                nxt[nn] = w
                                nn += 1
""",
    """                    v = _tet_vol(ut, a, b, cc, dd, k, edge0, sign)
                    if v - tau < s_lim:  # TRIAL (fsp_tets_c.py): else it cannot object
                        lim = _tet_vol(u, a, b, cc, dd, k, edge0, sign) - tau
                        if s_lim < lim:
                            lim = s_lim
                        if v - tau < lim:
                            for w in (a, b, cc, dd):
                                if alpha[w] > 0.0 and not mark_v[w]:
                                    mark_v[w] = True
                                    nxt[nn] = w
                                    nn += 1
""",
)
swap('                    t = nk * c + k\n                    a, b = v0 + tet_off[k, 0]', '                    a, b = v0 + tet_off[k, 0]')
swap(
    """    @njit(cache=True)
    def _bsr3_matvec(indptr, indices, data, x, y):
""",
    """    @njit(cache=True)
    def _min_vol(U, D, H, W, tet_off, edge0, sign):
        \"\"\"The smallest tetrahedron of the whole mesh under U, with no array (fsp_tets_c.py).\"\"\"
        hw, row, plane = H * W, W - 1, (H - 1) * (W - 1)
        best = np.inf
        for c in range((D - 1) * plane):
            cz = c // plane
            rem = c - cz * plane
            cy = rem // row
            v0 = cz * hw + cy * W + (rem - cy * row)
            for k in range(sign.shape[0]):
                v = _tet_vol(
                    U, v0 + tet_off[k, 0], v0 + tet_off[k, 1], v0 + tet_off[k, 2],
                    v0 + tet_off[k, 3], k, edge0, sign,
                )  # fmt: skip
                if v < best:
                    best = v
        return best

    @njit(cache=True)
    def _bsr3_matvec(indptr, indices, data, x, y):
""",
)
swap(
    """        ut = u + d  # full step everywhere (d is zero off A)
        v_try = vol.copy()
        if COMPILED and mesh.dim == 3:  # the same sets, found with marks (_inflate_loop)
            _inflate_loop(
                u, d, alpha, ut, vol, v_try, A, s_lim, TAU, *mesh.shape, mesh.tet_off, EDGE0, SIGN
            )
        else:
""",
    """        ut = u + d  # full step everywhere (d is zero off A)
        if COMPILED and mesh.dim == 3:  # TRIAL (fsp_tets_c.py): nothing kept per tetrahedron
            _inflate_loop(u, d, alpha, ut, A, s_lim, TAU, *mesh.shape, mesh.tet_off, EDGE0, SIGN)
        else:
            v_try = vol.copy()
""",
)
swap(
    '        vol[:] = v_try  # equal to vol on every tet that was not re-evaluated\n',
    '        if vol is not None:\n            vol[:] = v_try  # equal to vol on every tet that was not re-evaluated\n',
)
swap(
    '    vol = np.full(mesh.n_simp, mesh.rest)  # the identity: every simplex is exactly at rest\n',
    '    lazy = COMPILED and mesh.dim == 3 and init is None  # TRIAL (fsp_tets_c.py): see inflate\n'
    '    vol = None if lazy else np.full(mesh.n_simp, mesh.rest)  # the identity: at rest\n',
)
swap(
    '    ut = u.copy()  # trial displacement; equal to u between Newton steps\n',
    """    if lazy and len(mus):  # the values at u, as the init= branch makes them
        vol = np.empty(mesh.n_simp)
        for a0 in range(0, mesh.n_simp, 3_000_000):
            vols_ids_into(mesh, u, np.arange(a0, min(mesh.n_simp, a0 + 3_000_000)), vol)
    vmin = _min_vol(u, *mesh.shape, mesh.tet_off, EDGE0, SIGN) if vol is None else vol.min()
    assert vmin > TAU, vmin  # the start is certified
    ut = u.copy()  # trial displacement; equal to u between Newton steps
""",
)
swap(
    "held back {held} of {n} vertices, L2={np.linalg.norm(u - u_in):.3f} min={vol.min():+.5f}'",
    "held back {held} of {n} vertices, L2={np.linalg.norm(u - u_in):.3f} min={vmin:+.5f}'",
)
open('fsp_tets_c.py', 'wb').write(src.encode('ascii'))
print('fsp_tets_c.py written,', src.count(nl), 'lines')
