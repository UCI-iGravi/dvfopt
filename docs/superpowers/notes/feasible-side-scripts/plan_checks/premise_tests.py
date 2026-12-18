"""The plan's own test code for Tasks 4 and 6, run against the trial's kernels through a
stand-in for the module the plan will build: premise_tests.py TRIAL S BLOCKS (FSP_CELL=c35|c6)."""

import contextlib
import pathlib
import sys
import types

import numpy as np

sys.path.insert(0, sys.argv[2])  # S: the solver and the counting scripts
sys.path.insert(0, sys.argv[1])  # the trial's folder
import cell_kernels as CK
import fsp_local as real

blocks = pathlib.Path(sys.argv[3])
CK.install()


class Tail(Exception):
    pass


SIX = object()


def mesh_cell(shape, table=None):
    if table is SIX and CK.ARM != 'c6':
        raise Tail
    m = CK.MeshC(shape)
    m.nq, m.table, m.T, m.slot = CK.NQ, CK._make_kinds(CK.ARM), CK.T, m.slot8
    return m


def assemble_slots(mesh, *a):
    return (CK.assemble_slots if isinstance(mesh, CK.MeshC) else real.assemble_slots)(mesh, *a)


fl = types.SimpleNamespace(
    CORNER=real.CORNER,
    TAU=real.TAU,
    COMPILED=True,
    MeshCell=mesh_cell,
    Mesh3=real.Mesh3,
    CELL_SIX=SIX,
    CELL_ALL=None,
    assemble_slots=assemble_slots,
)


class MP:
    def setattr(self, *a):
        pass

    def context(self):
        return contextlib.nullcontext(self)


class Mark:
    def __getattr__(self, name):
        return lambda *a, **k: lambda f: f


pytest = types.SimpleNamespace(mark=Mark(), raises=None, approx=None)
sb = types.SimpleNamespace(
    noise=lambda shape, seed, sigma=0.6: np.random.default_rng(seed).normal(0, sigma, shape)
)
ns = dict(fl=fl, sb=sb, np=np, pytest=pytest, compiled_only=lambda f: f, crops=lambda f: f)
for k in (4, 6):
    exec(
        compile((blocks / f'block{k:02d}.py').read_text(encoding='utf-8'), f'block{k}', 'exec'), ns
    )
print(
    'arm',
    CK.ARM,
    '| conditions',
    CK.NQ,
    '| members',
    sum(len(c) for c in fl.MeshCell((2, 3, 3)).table[0]),
    '| edges',
    len(fl.MeshCell((2, 3, 3)).table[1]),
)
if CK.ARM == 'c35':
    try:
        ns['test_the_35_conditions_are_the_tests_of_the_independent_code'](MP())
    except Tail:
        print(
            'ok: the 35 conditions are the tests of the independent code (up to the six-mesh tail)'
        )
    ns['test_the_cell_assembly_is_dense_algebra']()
    print('ok: the cell assembly is dense algebra (1e-13)')
    ns['test_the_compiled_curvature_is_the_member_wise_positive_part']()
    print('ok: the compiled curvature is the member-wise positive part (1e-12)')
else:
    ns['test_the_six_as_cell_conditions_are_the_six_as_tetrahedra']()
    print('ok: the six as cell conditions are the six as tetrahedra (values, gradients, assembly)')
    _u, U, mesh, ids, tv, kind = ns['_cells']()
    m3 = real.Mesh3((4, 5, 6))
    tv3, k3 = m3.simplices(ids)
    print(
        'ok: six mesh',
        mesh.nq,
        all(len(set(r)) == 4 for r in tv.tolist()),
        np.abs(mesh.vols(U, tv, kind) - m3.vols(U, tv3, k3)).max(),
    )
