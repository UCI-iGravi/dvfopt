"""Feasible-side projection with LOCAL work - research probe, NOT part of the dvfopt package.

Context and results: docs/superpowers/notes/2026-11-17-3d-review-feasible-side-projection.md

Same problem and same invariant as fsp_probe.py (start at the identity, never leave the
fold-free set, pull toward the input). Three changes make the work scale with the folded
region instead of with the volume:

1. Barrier with compact support (the incremental-potential-contact form):

       b(s) = -(s - S_HAT)^2 * ln(s / S_HAT)   for 0 < s < S_HAT,   0 otherwise

   where s = V - TAU is a tet's slack. Tets with slack above S_HAT contribute nothing, so
   a healthy voxel that has reached the input stays EXACTLY there, and the linear system
   only involves the vertices of low-slack tets.

2. Phase 0, inflation. From the identity every vertex moves straight toward its input
   value; a tet that would drop below slack S_HAT / 2 halves the step of its own four
   vertices; repeat to a fixed point. Healthy regions land exactly on the input, the
   held-back vertices mark the fold neighbourhoods, and no tet starts deep in the barrier.

3. Phase 1, Newton per region. The vertices that still move split into connected regions
   (connected through shared tets). Regions do not interact, so each takes its own
   Newton step with its own step length and its own merit check, and is retired for
   the current barrier level once its Newton decrement is small. One dense region
   therefore no longer throttles the rest of the volume.
   The vertices of a retired region are settled: they stay where they are, and an active
   simplex whose vertices are all settled is left out of the system. A settled vertex that
   shares a simplex with a vertex that is not settled is not an unknown either: it would
   move without the forces of the settled simplices around it, which the merit counts. It
   stays put at that step, and a mover beside it makes it live again for the next.
   The Newton matrix is the identity, plus the Gauss-Newton barrier term J^T diag(kappa b'') J,
   plus, per active simplex, the positive semi-definite part of kappa b'(s) Hess V, projected
   separately (this is stiffer than projecting the whole per-simplex barrier Hessian, as
   incremental potential contact does). The Newton decrement that retires a region (tol) is
   measured in this matrix. Without the last term the data pull slides vertices along a
   curved simplex, the slack decays step after step to ~1e-10, and the factorisation meets
   a zero pivot; the term grows like mu/s and turns the step away from the wall.
   A region is retired when its decrement is at most tol times
   (1 + its merit); the 3D default is 1e-3 because on the sixteen 3D gate artefacts it ends at
   most 0.56 % farther than 1e-5 with 45 % fewer Newton steps; 2D keeps 1e-5: on the 40 folded
   small 2D cases 1e-3 saves 24 % of the Newton steps and 6 % of the time, and one case ends 8 %
   farther (gate G2-2D of the note).
   After the halving, the length of a cut step is refined upward by `refine` further trials
   (a + a/2, then +- a/4), each under the same two tests. The 3D default is 2: on the sixteen 3D
   gate artefacts it takes 17 % fewer Newton steps and no field ends more than 0.05 % farther
   (gate G3 of the note); 2D keeps 0 (not gated).
   The halving does not evaluate lengths that are certain to be refused. Along a step every
   vertex moves on a straight line, so the volume of a tetrahedron is a cubic in the length;
   one compiled pass (_refused_lengths) counts, per region, the lengths 1, 1/2, ... that one of
   its tetrahedra refuses by far more than rounding, and the region starts at the first
   length that is not refused so. Every length from there on is evaluated as before, so no
   result changes, and the trials counter still counts the skipped lengths (3D, compiled
   path; the NumPy path tries every length). Measured on full-width slabs of a raw volume:
   the same fields bit for bit, 21 to 23 % less time a Newton step on the first band's slabs,
   8 % on an ordinary slab.
   A region can get stuck: its step is cut to a ten-thousandth of the Newton step, the model
   promises a large decrease and the step delivers almost none, so the region is never retired,
   and every vertex that shares a simplex with a mover is live again, so it grows until the step
   cap. A region that is not retired and whose step gained at most `hold` * tol * (1 + its merit),
   or that could not step, is held for the rest of the level. The 3D default is 0.1; 2D keeps 0.
   On the sixteen 3D gate artefacts it takes 6.7 % fewer Newton steps and half the passes of the
   step-length loop, no field ends more than 0.03 % farther, and the step count of the raw block,
   which scattered between 103 and 126 over five copies differing by 1e-12 px, stays between 83
   and 101 (gate G5 of the note).

4. Slab by slab (fsp_slabs, slab=N on the command line). Each Newton step gives every connected
   region of moving vertices one step length, so on a large field whose folds join into one region
   the easy bands wait for the hardest one. fsp_slabs does block coordinate descent over slabs of
   planes along z: per barrier level each slab is solved by fsp_local with every other plane held.
   Every paste is certified by construction: a simplex either lies inside the block that was solved
   (where fsp_local kept every simplex above TAU) or has no vertex that moved. Measured: the 48-plane
   sub-slab as two slabs of 24 ends at L2 103.281 against 103.302 for the whole field at once; on a
   typical band slabs of 24, 12 and 6 end within 0.14 % of each other. With workers=N the slabs of
   one colour (every second slab) are solved in N processes at the same time; they share no plane,
   so the result is that of the sequential order. A refused allocation is tried again after a
   wait (MEM_TRIES, MEM_WAIT).
   With resume=1 a run of the slab driver continues from the field and the record its earlier run
   saved after its last finished level, and ends on the same field as an uninterrupted run. The
   pair is refused when it is not that state of this input and these options. What can be lost is
   the level the run ended in.
   Files: a report saves its field under a new name, OUT/TAG.saved.<random>.npy, then moves the
   record OUT/TAG.json into place (that move is the commit: the record's key 'field' names the
   field), then tries once to move the field onto OUT/TAG.npy and removes older saved files. The
   system refuses to replace or remove a file another program holds open (a backup client can hold
   a 1.8 GB field for hours), so nothing that must succeed replaces an existing field file; when
   TAG.npy is held, the field stays in the saved file and the run ends with exit status 3 (the
   same command with resume=1 puts it in place later). Exit status 0: TAG.npy is the result.
   A command without resume= refuses to start when OUT/TAG.json exists (resume=0 starts afresh and
   replaces the saved files at its first report). Run one command per OUT folder and TAG at a
   time: two would remove each other's saved files. To stop a run with workers, stop its whole
   process tree (taskkill /PID <pid> /T /F on Windows); a worker otherwise goes on with its slab.

Optional multiscale start (start='multiscale'). The identity start moves each vertex a fraction
of the way to its input value and halves that fraction where a simplex objects; two neighbours on
different fractions differ by the difference of the fractions times the displacement, so it only
suits small displacements or isolated folds. The multiscale start first shifts every vertex by the
mean displacement (every simplex stays exactly at rest), then runs the same inflation toward
box-smoothed copies of the input of decreasing width (SIZES), and last toward the input itself, so
neighbouring vertices stay on nearly the same fraction at every scale.

Multigrid for the large linear solves (mg=K; 12 by default where it exists, mg=0 switches it
off). On the systems of a large slab (0.2 to 1.4 million unknowns) the diagonal CG uses up its
cg= iterations without solving them. With mg=K a large part of at least mg_min unknowns is
solved by K iterations of CG preconditioned by one V cycle of a multigrid on grid boxes: 2 x 2 x 2
boxes on every level, the interpolation constant on a box, the coarse matrix the sum of the fine
blocks of each pair of boxes, block Gauss-Seidel on the 3 x 3 blocks (one sweep forward before
the coarse correction, one backward after it), a dense Cholesky factor at MG_COARSEST rows.
There is no test on the residual: K iterations. It exists on the compiled 3D path with three
unknowns a vertex only (elsewhere the default is 0 and mg above 0 is refused), so on a field
with a part that large the compiled path and the NumPy path differ by more than rounding;
smaller parts keep the diagonal CG, and a field without a large part keeps the bits it has with
mg=0. Its dense factor and its dot products come from LAPACK and BLAS, so a pool and the
sequential order agree bit for bit only when the caller runs that library on one thread (the
four variables of THREAD_VARS at 1), as the workers do; the numba threads (threads=) change no
bit. A set-up that fails is reported on stderr and that solve takes the diagonal CG. Measured with
mg=12 and mg_min=150000 on a full raw volume against the same code without it, four workers,
under a like load of the machine (note, section 7): as many Newton steps (2,768 against 2,763),
every ordinary band within about 0.1 %, the first band 16 % closer, the run 29 % shorter
(1.63 h -> 1.15 h).

History of a floor on the slack in the second barrier weight. On a full raw volume a
handful of simplices are crushed to a slack of 1e-11 and less, their weights in the Newton
matrix (kappa b''(s), about 1 / s^2) are then 1e18 to 1e20, and the coarse matrices of the
multigrid are no longer positive to rounding. A floor on the slack in that weight (1e-10)
was the first remedy (2026-11-29) and was removed on 2026-12-03, because since the
completion near the wall (near) two full raw volumes end the same with and without it (the
note, section 7).

Optional wide form of the Newton system (wide=THETA, off by default; the compiled 3D path
with three unknowns a vertex, as mg). The Newton system holds the simplices inside the
barrier's range (slack below S_HAT). A simplex outside it has no row, so nothing in the
model limits how far a step compresses it; on the first band of a raw volume a handful of
such simplices under a strong pull, with room left, then cut the step of a whole slab to
0.1 to 0.4 % of the Newton step. With wide=THETA, at every Newton step, G is the gradient
of the merit on the vertices that move (the pull of the data term plus the barrier's
forces) and q = grad V . G is what a simplex loses, to first order, under the step -G. A
simplex outside the range with q > THETA * slack joins the system with the weight
(q / (THETA * slack) - 1) / |grad V|^2 on its row and no barrier force: alone in the model
it then gives up THETA times its slack at the full step, whatever the pull. The merit, the
gradient, the step rules and the certificate are unchanged, the matrix only gains positive
semi-definite terms (a descent direction of the same merit), and where G is 0 no simplex
is added. Measured with a patched copy at THETA = 2 (note, section 7) on the first 49
planes of two raw volumes, all four levels, s_floor=1e-8 in both arms: the first band ends
10.1 % and 13.7 % closer to the input (L2 8,994.3 -> 8,087.5 and 4,267.1 -> 3,680.9), the
next band 8.2 % and 1.6 % closer, every field certified; an ordinary slab is unchanged
within 0.4 % at its first level. The step lengths themselves do not get longer (0.7 to
1.6 times), and the same weight on the simplices inside the range as well moved the later
levels by -3.7 to +4.6 %, so that form is not offered.

Completion of the linear solve near the wall (near=S; 1e-6 on the compiled 3D path with
three unknowns a vertex, off elsewhere). The iterations of a linear solve leave an error
that is small against the direction and large against the slack of a simplex close to the
wall: about 1e-7 of volume at the full step on a lone stiff row, up to 1e-5 in a crowded
cell at a slab's held plane. A simplex with less slack than that is compressed by the
error alone (with four times the iterations the same row gains volume), the step of its
region is cut to keep it feasible, and after one step that gains too little the hold takes
the region out for the level: from one saved field of a first band a level ended after 9
of its 60 steps with 481,538 vertices held. With near=S, after the linear solve of a
Newton step, Z is the volume gradients, on the unknown vertices, of the active simplices
whose slack is below S, and the direction x becomes x + Z^T y with
(Z H Z^T) y = Z (b - H x): the minimiser of the Newton model over x + span(Z^T), a
Galerkin correction (complete_near_wall: one dense system of at most NEAR_ROWS simplices,
the smallest slacks first). The model's value can only fall, so the direction stays a
descent direction of the same merit; the matrix, the gradient, the merit, the step rules
and the certificate are unchanged, and a step at which no active slack is below S is not
touched. Measured with a patched copy at S = 1e-6 (note, section 7): that level runs its
60 steps and ends 11.3 % closer (L2 9,127.9 -> 8,092.5); two other first-band levels end
0.27 % farther and 0.03 % closer; fourteen of the sixteen gate artefacts keep their bits
and all of them their 906 Newton steps, a 96-plane cut ends 0.005 % closer in the same
312 steps. On two full raw volumes against the solver without it, both certified: the
first band ends 0.87 % closer and 0.20 % farther, the band next to it 0.09 % farther and
0.49 % closer, no later band moves by more than 0.02 %, and the runs take 0.1 % more
Newton steps. Its dense system is solved by LAPACK, so a pool and the sequential order agree
bit for bit only when the caller runs that library on one thread (the four variables of
THREAD_VARS at 1), as the workers do (as with the dense factor of the multigrid); the numba
threads (threads=) change no bit. A dense solve that fails is reported on stderr and that
step keeps the direction as the linear solve left it.

Objective for barrier weight mu (kappa = mu / S_HAT^2, which matches the log barrier of
fsp_probe.py near the wall):

       1/2 ||u - u_in||^2 + kappa * sum_k b(V_k(u) - TAU)          mu -> 0

Every accepted iterate, in both phases, has all tet volumes above TAU (under
conditions='all': all 35 conditions of every cell).

usage (repo root, project venv):

    python docs/superpowers/notes/feasible-side-scripts/fsp_local.py FIELD.npy TAG \
        [mus=0.05,0.01,0.002,0.0004] [s_hat=0.05] [max_newton=60] [tol=1e-3] [refine=2] [hold=0.1] [cg=200] [rtol=1e-4] \
        [small=1500] [mg=12] [mg_min=150000] [wide=0] [near=1e-6] [start=identity|multiscale] [inplane=0] [conditions=six|all] [budget=SECONDS] [snap_every=0] [slab=N] [workers=1] [resume=0] [threads=CPUS] [out=benchmarks/output/feasible_side_local]

numba is optional (it makes the kernels faster; FSP_COMPILED=0 in the environment forces the NumPy path).
threads=N: the numba threads of the run (default: the CPU count; with slab= shared by the
workers, see fsp_slabs). It changes no result, so it is not recorded, and resume=1 may take
another count.

Exit status 0: OUT/TAG.npy is the result; 3: the result is whole in OUT/TAG.saved.*.npy because
another program holds TAG.npy open (run again with resume=1 once it is free); 4 (conditions=all
only): the result fails one of the tests counted at the end of the run (below), and the record
holds the counts; no file is removed, and 4 wins over 3. resume=1 compares
the options given on the command line. The record also holds the settings its levels were made
with (refine, hold, mg, mg_min, wide, near), and a continued run must have the same ones (the refusal names them; a record
from before mg was recorded was made without it and is continued with mg=0; a record made
with a floor on the slack other than 0 is continued without it, with a notice); the
compiled path is recorded too, and a difference is reported but not refused, since it changes
results at rounding level only (a run made with the multigrid is not continued on the NumPy
path, which has none: its settings differ). Each level's record also names the version of this file that
made it (CODE); resume=1 reports another version and continues, and a pool worker that
finds the file changed on disk since the run started refuses its solve. If numba is installed but cannot compile, a 3D run fails at its
first volume evaluation with a numba error; FSP_COMPILED=0 selects the NumPy path.

conditions=all (see fsp_local; the default six records nothing): it is among the options of a
run (a record without it was made under the six, and resume=1 refuses the other value); each
level's record also holds min_cond, the smallest of the 35 conditions over its field, and a level
whose min_cond is below THR fails as a level with folds does (TAG_FAILED.npy). At the end of the
run (also one cut by its budget, and a finished run resumed) the field, read from the file that
holds it, is counted under every test by other_measures.py and whole_cell.py, which share no code
with this file's kernels, and the counts go into the record under 'tests'. When every count in
TESTS_ZERO is 0 the run prints that the result passes the six, the ten, the usual check and the
whole-cell test, with the smallest values; otherwise it names the counts that are not 0 on stderr
and ends with exit status 4.

How a level ended is recorded. The statistics of a level (on_level, and with them the
record) carry exit, held and smin. exit is how the Newton loop of the level ended: 'cap'
(max_newton steps were taken), 'retired' (every region that still had a direction passed
the test that retires it), 'nothing moves' (no vertex had a direction: each one is on the
input, retired, fixed or held), 'no step' (no region could take a step), 'budget' (the
budget ended it) or 'no length' (the guard of the step-length loop, 80 passes; not expected,
since a region whose length has reached 0 leaves that loop). A vertex whose direction is
not finite (a linear solve that broke down) does not move at that step, and a line on
stderr counts them. held is the number of
vertices the hold took out during the level and smin the smallest slack V - TAU at its
end. A level that ends before its step cap with held above 0 was ended, in part or as a
whole, by the hold and not by convergence; in the first band of a raw volume that is the
stall of a crushed simplex (smin of 1e-12 and less). The slab driver records one such
entry per slab solve of a level under slabs (z: the planes [z0, z1) of the slab, then
newton, exit, held, smin; in the order the slabs were pasted) and ends the log line of a
slab with its exit and its held vertices. Nothing reads these keys: a record without them
is continued as before.

Nothing is stored per tet except its volume (8 bytes); tet vertices are computed from tet ids.
Limits (see the note, section 7): the big-region solve is the multigrid CG above for parts of at least mg_min
unknowns and Jacobi-PCG for smaller ones (and for all of them with mg=0, in 2D, with
inplane and on the NumPy path). With numba installed the
volume kernels and the halving loop of the start are compiled and give the bits of the NumPy
path, which does the same arithmetic. On a 3D field with three unknowns per vertex the Newton
matrix is then also assembled in compiled code, straight into block slots (assemble_slots,
solve_slots): the curvature term in closed form (the mathematics is in _psd_curv) in place of
an eigendecomposition per simplex, and no sparse algebra. Its large regions are solved by a
compiled CG loop (_pcg: the algorithm of SciPy's cg, the dot products summed in index
order). That changes results at rounding level; 2D, inplane=1 and the NumPy path keep the
sparse path. The NumPy path is the reference, and FSP_COMPILED=0 selects it.
Memory: a Newton step's working arrays are sized by the vertices off the input or in the system
and by the simplices that touch them; still the size of the volume are the state (displacement,
trial displacement, one float64 per simplex) and two index arrays per step (one on the sparse
path). The matrix is assembled HESS_CHUNK simplices at a time. Compiled 3D path: 1.15 KB per
simplex of the chunk, then 15 block slots per free vertex of the system (1.2 KB a vertex, used
or not) and, during the solve, a packed copy of the used blocks. Sparse path: a transient of 5
to 10 KB per simplex of the chunk (the per-simplex Hessians, their eigendecomposition and the
COO triplets), then the assembled matrix in several copies (the sum, the slice to the free
unknowns, the blocks of the solve). The cell element (conditions='all') keeps 27 block slots
per free vertex of the system (about 2.2 KB a vertex with the column ids), assembled by bands
of y layers, one band a numba thread, each band a pass over the active conditions (no buffer
per condition).
"""

import glob
import hashlib
import itertools
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

THR = 0.01  # certificate threshold
TAU = 0.0101  # barrier wall
KEEP = 0.1  # a Newton step may not take a tet below this fraction of its current slack
SKIP_MAX = 30  # at most this many step lengths (1, 1/2, ..., 2^-29) are refused by _refused_lengths
# the halving loop sets a length below 1e-12 to 0: no skipped length may be below it
assert 0.5**SKIP_MAX >= 1e-12
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
MEM_TRIES = 6  # a refused allocation is tried this many times in all ...
MEM_WAIT = 120.0  # ... with this many seconds before each new try
FILE_TRIES = 6  # a refused move of the record is tried this many times in all ...
FILE_WAIT = 10.0  # ... with this many seconds before each new try

# the repo's fixed 6-tet (Kuhn) decomposition: dvfopt/jacobian/tetrahedron_sign.py
TETS = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
)
SIGN = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0])
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


TRANS = np.array(
    [[-1.0, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
)  # vertex slot -> edge: e = TRANS^T u
TQ = TRANS @ (np.eye(3) - 1.0 / 6.0)  # (4, 3), orthonormal columns: see _psd_curv

CORNER = np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)], dtype=np.float64)
EDGE0 = (
    CORNER[TETS[:, 1:]] - CORNER[TETS[:, :1]]
)  # (6, 3, 3): rest edge vectors AB, AC, AD of each tet kind


try:  # optional: the kernels below do the arithmetic of Mesh3.vols, operation for operation
    import numba
    from numba import njit, prange
except ImportError:
    numba = njit = None
# FSP_COMPILED=0 in the environment forces the NumPy path: the reference. The compiled curvature
# term differs from it at rounding level, and the linear solves amplify that to about 1e-3 px over a run.
COMPILED = njit is not None and os.environ.get('FSP_COMPILED', '1') != '0'
# The identity of this code: twelve hex digits of the sha256 of this file, its line ends read as
# LF so that a checkout with other line ends is the same code. Each level's record names it,
# resume=1 reports a difference, and a slab solve in a worker refuses another one.
with open(__file__, 'rb') as _fh:
    CODE = hashlib.sha256(_fh.read().replace(b'\r\n', b'\n')).hexdigest()[:12]


def _dot3(a, b):
    """Row-wise dot product of two (m, 3) arrays, added as (first + third) + second. That is
    the order np.einsum('ij,ij->i') had on the NumPy build every result so far was made with
    (two accumulators in its scalar tail); it is written out so that every NumPy build and
    the compiled kernel do the same arithmetic."""
    return (a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]) + a[:, 1] * b[:, 1]


if njit:

    @njit(cache=True)
    def _low_after_c(low, tid, v_new, tau, s_hat):
        """low_after for a non-empty tid, in one merge: an id of low that is not in tid stays,
        an id of tid is in when v_new - tau < s_hat (subtract first, NaN is out), as NumPy."""
        out = np.empty(low.size + tid.size, dtype=low.dtype)
        i = 0
        j = 0
        k = 0
        nl = low.size
        nt = tid.size
        while i < nl or j < nt:
            if j == nt or (i < nl and low[i] < tid[j]):
                out[k] = low[i]
                k += 1
                i += 1
            else:
                if i < nl and low[i] == tid[j]:
                    i += 1
                if v_new[j] - tau < s_hat:
                    out[k] = tid[j]
                    k += 1
                j += 1
        return out[:k].copy()

    @njit(cache=True)
    def _unsettle(settled, tv_m, tlab, alpha):
        """settled[tv_m[alpha[tlab] > 0]] = False, without the index arrays."""
        for r in range(tv_m.shape[0]):
            if alpha[tlab[r]] > 0:
                for c in range(tv_m.shape[1]):
                    settled[tv_m[r, c]] = False

    @njit(cache=True)
    def _region_terms(
        sel, A, vlab, alpha, u, u_in, dA, uA, store, tlab, vals, s_old, tau, s_hat, kap, keep,
        data, barr, obj,
    ):  # fmt: skip
        """The sums and flags of a trial pass over the regions r with sel[r], as the NumPy lines
        they replace make them: data[r] += 0.5 * ((d0 * d0 + d1 * d1) + d2 * d2) over its
        vertices i in ascending order (np.bincount of ((x - u_in[A]) ** 2).sum(1)), with
        x = u[A[i]] + alpha[r] * dA[i] stored to uA[i] when store; barr[r] += kap * bar(s, s_hat)
        over its conditions j in ascending order with 0 < s < s_hat, s = vals[j] - tau (barsum);
        obj[r] = True when not s >= keep * s_old[j] (a NaN objects). data and barr come zero,
        obj False. Its bits rest on numba's scalar np.log equalling NumPy's array np.log
        (checked before the build with numba 0.67, NumPy 2.5.2, no SVML, on the workstation);
        after an upgrade of NumPy or numba, or on another processor, the baseline tests of
        test_fsp_speed.py (the small cases, FSP_CROPS=1, FSP_BAND=1) say whether the stored
        bits still hold."""
        for i in range(A.size):
            r = vlab[i]
            if sel[r]:
                a = A[i]
                x0 = u[a, 0] + alpha[r] * dA[i, 0]
                x1 = u[a, 1] + alpha[r] * dA[i, 1]
                x2 = u[a, 2] + alpha[r] * dA[i, 2]
                if store:
                    uA[i, 0] = x0
                    uA[i, 1] = x1
                    uA[i, 2] = x2
                d0 = x0 - u_in[a, 0]
                d1 = x1 - u_in[a, 1]
                d2 = x2 - u_in[a, 2]
                data[r] += 0.5 * ((d0 * d0 + d1 * d1) + d2 * d2)
        for j in range(tlab.size):
            r = tlab[j]
            if sel[r]:
                s = vals[j] - tau
                if s < s_hat and s > 0:
                    d = s - s_hat
                    barr[r] += kap * ((-(d * d)) * np.log(s / s_hat))
                if not (s >= keep * s_old[j]):
                    obj[r] = True

    @njit(cache=True)
    def _ctouch(verts, D, H, W, flag):
        """flag[c] = True for every cell c that has a corner in verts (int64 vertex ids): a
        vertex (z, y, x) touches the cells (z - dz, y - dy, x - dx), dz, dy, dx in {0, 1}, that
        lie inside the grid of cells; cell id as in MeshCell.touching."""
        hw = H * W
        for i in range(verts.size):
            v = verts[i]
            z = v // hw
            rem = v - z * hw
            y = rem // W
            x = rem - y * W
            for k in range(8):
                cz = z - ((k >> 2) & 1)
                cy = y - ((k >> 1) & 1)
                cx = x - (k & 1)
                if cz >= 0 and cz < D - 1 and cy >= 0 and cy < H - 1 and cx >= 0 and cx < W - 1:
                    flag[(cz * (H - 1) + cy) * (W - 1) + cx] = True

    @njit(cache=True)
    def _take_sel(dst, src, ok, tlab):
        """dst[j] = src[j] for every j with ok[tlab[j]] (dst[ok[tlab]] = src[ok[tlab]])."""
        for j in range(tlab.size):
            if ok[tlab[j]]:
                dst[j] = src[j]

    @njit(cache=True)
    def _tet_vol(U, a, b, c, d, k, edge0, sign):
        """The volume of the tetrahedron of kind k on the vertices a, b, c, d under the
        displacement U: Mesh3.vols, operation for operation (the dot product as in _dot3)."""
        ab0 = edge0[k, 0, 0] + (U[b, 0] - U[a, 0])
        ab1 = edge0[k, 0, 1] + (U[b, 1] - U[a, 1])
        ab2 = edge0[k, 0, 2] + (U[b, 2] - U[a, 2])
        ac0 = edge0[k, 1, 0] + (U[c, 0] - U[a, 0])
        ac1 = edge0[k, 1, 1] + (U[c, 1] - U[a, 1])
        ac2 = edge0[k, 1, 2] + (U[c, 2] - U[a, 2])
        ad0 = edge0[k, 2, 0] + (U[d, 0] - U[a, 0])
        ad1 = edge0[k, 2, 1] + (U[d, 1] - U[a, 1])
        ad2 = edge0[k, 2, 2] + (U[d, 2] - U[a, 2])
        c0 = ac1 * ad2 - ac2 * ad1
        c1 = ac2 * ad0 - ac0 * ad2
        c2 = ac0 * ad1 - ac1 * ad0
        return sign[k] * ((ab0 * c0 + ab2 * c2) + ab1 * c1) / 6.0

    @njit(cache=True)
    def _vols3_rows(U, tv, kind, rows, out, edge0, sign):
        """out[rows] = the volumes of the tetrahedra tv[rows] (vertex ids) of kinds kind[rows]."""
        for i in range(rows.size):
            r = rows[i]
            out[r] = _tet_vol(U, tv[r, 0], tv[r, 1], tv[r, 2], tv[r, 3], kind[r], edge0, sign)

    @njit(cache=True)
    def _vols3_ids(U, ids, out, H, W, tet_off, edge0, sign):
        """out[ids] = the volumes of the tetrahedra with these ids; the vertex ids come from
        the tet id as in Mesh3.simplices, with no index array."""
        hw1, w1, hw = (H - 1) * (W - 1), W - 1, H * W
        for i in range(ids.size):
            t = ids[i]
            cell = t // 6
            k = t - cell * 6
            cz = cell // hw1
            rem = cell - cz * hw1
            cy = rem // w1
            v0 = cz * hw + cy * W + (rem - cy * w1)
            out[t] = _tet_vol(
                U, v0 + tet_off[k, 0], v0 + tet_off[k, 1], v0 + tet_off[k, 2], v0 + tet_off[k, 3],
                k, edge0, sign,
            )  # fmt: skip

    @njit(cache=True)
    def _uf_labels(tl, rep, nA, vlab):
        """Union-find over the nA moving vertices: each simplex row of tl (local ids, -1 = not
        moving) joins its moving vertices to rep. Fills vlab with the component numbers in the
        order of the lowest vertex of each (the numbering of SciPy) and returns their count."""
        parent = np.arange(nA)
        for i in range(tl.shape[0]):
            r = rep[i]
            if r < 0:
                continue
            for j in range(tl.shape[1]):
                t = tl[i, j]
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
        return count

    @njit(cache=True)
    def _det3(x0, x1, x2, y0, y1, y2, z0, z1, z2):
        """x . (y cross z)"""
        return x0 * (y1 * z2 - y2 * z1) + x1 * (y2 * z0 - y0 * z2) + x2 * (y0 * z1 - y1 * z0)

    @njit(cache=True)
    def _refused_lengths(U0, U1, tv, kind, tlab, s_old, keep, kmax, edge0, sign, out):
        """out[r] = max(out[r], k): region r need not try the step lengths 1, 1/2, ..., 2^-(k-1),
        because at each of them one of its tetrahedra clearly breaks the step rule
        s_new >= keep * s_old. U0 is the field, U1 the field after the full step (a = 1). Every
        vertex moves on a straight line, so the volume of a tetrahedron along the step is a cubic,
        V(a) = V(0) + a c1 + a^2 c2 + a^3 c3, with coefficients from its edges e at U0 and their
        change q over the full step. "Clearly": by more than 1e-9 of the size of the terms,
        (E + a Q)^3 with E and Q the largest 1-norms of an edge and of its change; the cubic and
        the direct kernel differ by rounding only, measured at 4e-17 of that for displacements of
        a pixel and 4e-13 for displacements of 10,000 pixels (it grows with the size of the
        displacements, not of the step), so the direct kernel refuses every length counted here.
        A length that is not counted (also every nan) is left to the direct kernel. tv: (m, 4)
        vertex ids, kind: (m,) kinds, tlab: (m,) region of each tetrahedron, s_old: (m,) its slack
        at U0, out: one integer a region."""
        for i in range(tv.shape[0]):
            a, b, c, d = tv[i, 0], tv[i, 1], tv[i, 2], tv[i, 3]
            p0 = U0[b, 0] - U0[a, 0]
            p1 = U0[b, 1] - U0[a, 1]
            p2 = U0[b, 2] - U0[a, 2]
            r0 = U0[c, 0] - U0[a, 0]
            r1 = U0[c, 1] - U0[a, 1]
            r2 = U0[c, 2] - U0[a, 2]
            t0 = U0[d, 0] - U0[a, 0]
            t1 = U0[d, 1] - U0[a, 1]
            t2 = U0[d, 2] - U0[a, 2]
            q00 = (U1[b, 0] - U1[a, 0]) - p0
            q01 = (U1[b, 1] - U1[a, 1]) - p1
            q02 = (U1[b, 2] - U1[a, 2]) - p2
            q10 = (U1[c, 0] - U1[a, 0]) - r0
            q11 = (U1[c, 1] - U1[a, 1]) - r1
            q12 = (U1[c, 2] - U1[a, 2]) - r2
            q20 = (U1[d, 0] - U1[a, 0]) - t0
            q21 = (U1[d, 1] - U1[a, 1]) - t1
            q22 = (U1[d, 2] - U1[a, 2]) - t2
            Q = max(
                abs(q00) + abs(q01) + abs(q02),
                abs(q10) + abs(q11) + abs(q12),
                abs(q20) + abs(q21) + abs(q22),
            )
            if not Q > 0.0:  # this tetrahedron does not move (or nan)
                continue
            k = kind[i]
            e00 = edge0[k, 0, 0] + p0
            e01 = edge0[k, 0, 1] + p1
            e02 = edge0[k, 0, 2] + p2
            e10 = edge0[k, 1, 0] + r0
            e11 = edge0[k, 1, 1] + r1
            e12 = edge0[k, 1, 2] + r2
            e20 = edge0[k, 2, 0] + t0
            e21 = edge0[k, 2, 1] + t1
            e22 = edge0[k, 2, 2] + t2
            E = max(
                abs(e00) + abs(e01) + abs(e02),
                abs(e10) + abs(e11) + abs(e12),
                abs(e20) + abs(e21) + abs(e22),
            )
            g = sign[k] / 6.0
            c1 = g * (
                _det3(q00, q01, q02, e10, e11, e12, e20, e21, e22)
                + _det3(e00, e01, e02, q10, q11, q12, e20, e21, e22)
                + _det3(e00, e01, e02, e10, e11, e12, q20, q21, q22)
            )
            c2 = g * (
                _det3(q00, q01, q02, q10, q11, q12, e20, e21, e22)
                + _det3(q00, q01, q02, e10, e11, e12, q20, q21, q22)
                + _det3(e00, e01, e02, q10, q11, q12, q20, q21, q22)
            )
            c3 = g * _det3(q00, q01, q02, q10, q11, q12, q20, q21, q22)
            s0 = s_old[i]
            lim = keep * s0
            n = 0
            al = 1.0
            while n < kmax:
                m = E + al * Q
                if s0 + al * (c1 + al * (c2 + al * c3)) < lim - 1e-9 * (m * m * m):
                    n += 1
                    al *= 0.5
                else:
                    break
            r = tlab[i]
            if n > out[r]:
                out[r] = n

    @njit(cache=True)
    def _inflate_loop(u, d, alpha, ut, vol, v_try, ch, s_lim, tau, D, H, W, tet_off, edge0, sign):
        """The halving loop of one inflation pass (inflate), with marks in place of sorted id
        lists: the same sets, so the same bits. ch holds the vertices whose trial step is new
        (on entry every vertex that tries). Per round the simplices of every cell with a corner
        in ch are evaluated at ut (every simplex when ch is more than half the vertices, as
        Mesh3.chunks does); the vertices of those that object and can still give (alpha > 0)
        are halved and make the next ch. The order does not matter: a simplex's volume depends
        on ut alone, and a vertex is halved once per round however many simplices object."""
        n = u.shape[0]
        hw, row, plane = H * W, W - 1, (H - 1) * (W - 1)
        ncell = (D - 1) * plane
        mark_v = np.zeros(n, dtype=np.bool_)
        mark_c = np.zeros(ncell, dtype=np.bool_)
        cells = np.empty(min(8 * ch.size, ncell), dtype=np.int64)
        cur = ch.copy()
        nxt = np.empty(ch.size, dtype=np.int64)
        ncur = cur.size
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
                for k in range(6):
                    t = 6 * c + k
                    a, b = v0 + tet_off[k, 0], v0 + tet_off[k, 1]
                    cc, dd = v0 + tet_off[k, 2], v0 + tet_off[k, 3]
                    v = _tet_vol(ut, a, b, cc, dd, k, edge0, sign)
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
    def _bsr3_matvec(indptr, indices, data, x, y):
        """y = A x for A in 3 x 3 blocks (SciPy's BSR arrays, the blocks of a row sorted by
        column). Each row is summed left to right from zero, as SciPy's CSR product sums it,
        so y is that product bit for bit (a stored zero adds nothing); the three rows of a
        block row run in three registers at once, which is where the time is saved."""
        for i in range(indptr.size - 1):
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            for jj in range(indptr[i], indptr[i + 1]):
                j = 3 * indices[jj]
                x0, x1, x2 = x[j], x[j + 1], x[j + 2]
                s0 += data[jj, 0, 0] * x0
                s0 += data[jj, 0, 1] * x1
                s0 += data[jj, 0, 2] * x2
                s1 += data[jj, 1, 0] * x0
                s1 += data[jj, 1, 1] * x1
                s1 += data[jj, 1, 2] * x2
                s2 += data[jj, 2, 0] * x0
                s2 += data[jj, 2, 1] * x1
                s2 += data[jj, 2, 2] * x2
            y[3 * i] = s0
            y[3 * i + 1] = s1
            y[3 * i + 2] = s2

    @njit(cache=True, error_model='numpy')
    def _pcg(indptr, indices, data, dinv, b, rtol, maxiter):
        """Jacobi-preconditioned CG from x = 0 on a matrix in 3 x 3 blocks (its product is
        _bsr3_matvec; dinv is one over its diagonal): scipy.sparse.linalg.cg statement for
        statement, in one compiled loop. It stops before an iteration when |r| < rtol |b|,
        else after maxiter. The norms and dot products are summed in index order, so the
        result differs from SciPy's at rounding level. Its divisions follow IEEE as NumPy's do
        (error_model='numpy'): a breakdown gives nan, as in SciPy, where numba's default would
        raise. Returns (x, iterations done)."""
        n = b.size
        x = np.zeros(n)
        bb = 0.0
        for i in range(n):
            bb += b[i] * b[i]
        if bb == 0.0:
            return x, 0
        atol = rtol * np.sqrt(bb)
        r = b.copy()
        p = np.empty(n)
        q = np.empty(n)
        rr = bb
        rho = 0.0
        for i in range(n):
            rho += r[i] * (dinv[i] * r[i])
        rho_prev = 1.0
        for it in range(maxiter):
            if np.sqrt(rr) < atol:
                return x, it
            if it > 0:
                beta = rho / rho_prev
                for i in range(n):
                    p[i] = p[i] * beta + dinv[i] * r[i]
            else:
                for i in range(n):
                    p[i] = dinv[i] * r[i]
            _bsr3_matvec(indptr, indices, data, p, q)
            pq = 0.0
            for i in range(n):
                pq += p[i] * q[i]
            alpha = rho / pq
            rho_prev = rho
            rr = 0.0
            rho = 0.0
            for i in range(n):
                x[i] += alpha * p[i]
                ri = r[i] - alpha * q[i]
                r[i] = ri
                rr += ri * ri
                rho += ri * (dinv[i] * ri)
        return x, maxiter

    @njit(cache=True)
    def _gs_sweep(indptr, indices, data, dinv, b, x, forward):
        """One block Gauss-Seidel sweep for A x = b on a matrix in 3 x 3 blocks, in place,
        forward or backward over the block rows; dinv: the inverses of the diagonal blocks."""
        nb = indptr.size - 1
        for k in range(nb):
            i = k if forward else nb - 1 - k
            r0, r1, r2 = b[3 * i], b[3 * i + 1], b[3 * i + 2]
            for jj in range(indptr[i], indptr[i + 1]):
                j = indices[jj]
                if j == i:
                    continue
                x0, x1, x2 = x[3 * j], x[3 * j + 1], x[3 * j + 2]
                r0 -= data[jj, 0, 0] * x0 + data[jj, 0, 1] * x1 + data[jj, 0, 2] * x2
                r1 -= data[jj, 1, 0] * x0 + data[jj, 1, 1] * x1 + data[jj, 1, 2] * x2
                r2 -= data[jj, 2, 0] * x0 + data[jj, 2, 1] * x1 + data[jj, 2, 2] * x2
            x[3 * i] = dinv[i, 0, 0] * r0 + dinv[i, 0, 1] * r1 + dinv[i, 0, 2] * r2
            x[3 * i + 1] = dinv[i, 1, 0] * r0 + dinv[i, 1, 1] * r1 + dinv[i, 1, 2] * r2
            x[3 * i + 2] = dinv[i, 2, 0] * r0 + dinv[i, 2, 1] * r1 + dinv[i, 2, 2] * r2

    @njit(cache=True)
    def _coarsen(indptr, indices, data, agg, cz, cy, cx, Hc, colsc):
        """Hc[I, s] += every block (i, j) with row i in box I and column j in box J, where s
        is the slot of J - I among the 27 neighbouring boxes; colsc[I, s] = J. agg: the box
        of each row; cz, cy, cx: the grid coordinates of each box."""
        for i in range(indptr.size - 1):
            bi = agg[i]
            for jj in range(indptr[i], indptr[i + 1]):
                bj = agg[indices[jj]]
                s = (cz[bj] - cz[bi] + 1) * 9 + (cy[bj] - cy[bi] + 1) * 3 + (cx[bj] - cx[bi] + 1)
                colsc[bi, s] = bj
                for p in range(3):
                    for e in range(3):
                        Hc[bi, s, p, e] += data[jj, p, e]

    @njit(cache=True)
    def _restrict(agg, r, rc):
        """rc[box] += r[row] for every row (3 entries a row): the transpose of _prolong_add."""
        for i in range(agg.size):
            b = 3 * agg[i]
            rc[b] += r[3 * i]
            rc[b + 1] += r[3 * i + 1]
            rc[b + 2] += r[3 * i + 2]

    @njit(cache=True)
    def _prolong_add(agg, xc, x):
        """x[row] += xc[box of the row] (3 entries a row): interpolation constant on a box."""
        for i in range(agg.size):
            b = 3 * agg[i]
            x[3 * i] += xc[b]
            x[3 * i + 1] += xc[b + 1]
            x[3 * i + 2] += xc[b + 2]

    @njit(cache=True)
    def _eig3(A, Q):
        """Cyclic Jacobi on the symmetric 3 x 3 matrix A (overwritten: its diagonal becomes
        the eigenvalues); Q becomes the orthonormal eigenvectors, as columns."""
        for i in range(3):
            for j in range(3):
                Q[i, j] = 1.0 if i == j else 0.0
        for _sweep in range(40):
            off = A[0, 1] * A[0, 1] + A[0, 2] * A[0, 2] + A[1, 2] * A[1, 2]
            dia = A[0, 0] * A[0, 0] + A[1, 1] * A[1, 1] + A[2, 2] * A[2, 2]
            if off <= 1e-30 * dia or off == 0.0:
                break
            for p in range(2):
                for q in range(p + 1, 3):
                    apq = A[p, q]
                    if apq == 0.0:
                        continue
                    theta = (A[q, q] - A[p, p]) / (2.0 * apq)
                    t = 1.0 / (abs(theta) + np.sqrt(theta * theta + 1.0))
                    if theta < 0.0:
                        t = -t
                    c = 1.0 / np.sqrt(t * t + 1.0)
                    s = t * c
                    r = 3 - p - q  # the third index
                    arp, arq = A[r, p], A[r, q]
                    A[r, p] = c * arp - s * arq
                    A[p, r] = A[r, p]
                    A[r, q] = s * arp + c * arq
                    A[q, r] = A[r, q]
                    A[p, p] -= t * apq
                    A[q, q] += t * apq
                    A[p, q] = 0.0
                    A[q, p] = 0.0
                    for k in range(3):
                        qkp, qkq = Q[k, p], Q[k, q]
                        Q[k, p] = c * qkp - s * qkq
                        Q[k, q] = s * qkp + c * qkq

    @njit(cache=True)
    def _psd_curv(U, tv, kind, w1, out, edge0, sign, tq):
        """out[t] (12 x 12) = the positive semi-definite part of w1[t] * Hess V_t, in closed form.

        The 12 displacement components of a tetrahedron, less its three translations, are 9
        coordinates y with u = Q12 y, Q12 = kron(TQ, I3), TQ = TRANS (I - J/6) (J the 3 x 3
        matrix of ones); TQ has orthonormal columns. In y the volume is SIGN det(Y) / 3, where
        the rows of the 3 x 3 matrix Y are the three edge vectors less a sixth of their sum.
        With Y = U S V^T (U, V rotations, S = diag(s1, s2, s3), s3 signed) the Hessian of det
        at Y has the eigenpairs (u_i v_j^T + u_j v_i^T) / sqrt 2 with eigenvalue -s_k, and
        (u_i v_j^T - u_j v_i^T) / sqrt 2 with +s_k (three of each: (i, j, k) cyclic), and
        sum_i z_i u_i v_i^T with mu for the eigenpairs (mu, z) of
        [[0, s3, s2], [s3, 0, s1], [s2, s1, 0]]. The positive part of c times that Hessian
        (c = w1 SIGN / 3) is the sum of c lambda m m^T over the eigenpairs with c lambda > 0;
        a mode m (3 x 3) maps to the 12 vertex components as vec(TQ m). Equal to the
        eigendecomposition of the 12 x 12 Hessian to rounding (6e-15 per simplex measured)."""
        Y = np.empty((3, 3))
        G = np.empty((3, 3))
        Vm = np.empty((3, 3))
        Um = np.empty((3, 3))
        A = np.empty((3, 3))
        Z = np.empty((3, 3))
        s = np.empty(3)
        dm = np.empty((3, 3))
        g = np.empty(12)
        r2 = np.sqrt(0.5)
        for t in range(tv.shape[0]):
            if w1[t] == 0.0:  # no first weight (a simplex the wide form brought in): no curvature
                P = out[t]
                for i in range(12):
                    for j in range(12):
                        P[i, j] = 0.0
                continue
            k = kind[t]
            a = tv[t, 0]
            for i in range(3):
                b = tv[t, i + 1]
                for cpt in range(3):
                    Y[i, cpt] = edge0[k, i, cpt] + (U[b, cpt] - U[a, cpt])
            for cpt in range(3):
                m3 = (Y[0, cpt] + Y[1, cpt] + Y[2, cpt]) / 6.0
                Y[0, cpt] -= m3
                Y[1, cpt] -= m3
                Y[2, cpt] -= m3
            # Y = U S V^T through the eigenvectors of Y^T Y, the two largest singular values first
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
            if i0 != 0 or i1 != 1:  # reorder the columns of Vm to (i0, i1, i2)
                for row in range(3):
                    x0, x1, x2 = Vm[row, i0], Vm[row, i1], Vm[row, i2]
                    Vm[row, 0] = x0
                    Vm[row, 1] = x1
                    Vm[row, 2] = x2
            # third column = first x second: a rotation whatever the signs Jacobi returned
            Vm[0, 2] = Vm[1, 0] * Vm[2, 1] - Vm[2, 0] * Vm[1, 1]
            Vm[1, 2] = Vm[2, 0] * Vm[0, 1] - Vm[0, 0] * Vm[2, 1]
            Vm[2, 2] = Vm[0, 0] * Vm[1, 1] - Vm[1, 0] * Vm[0, 1]
            for j in range(2):
                x0 = Y[0, 0] * Vm[0, j] + Y[0, 1] * Vm[1, j] + Y[0, 2] * Vm[2, j]
                x1 = Y[1, 0] * Vm[0, j] + Y[1, 1] * Vm[1, j] + Y[1, 2] * Vm[2, j]
                x2 = Y[2, 0] * Vm[0, j] + Y[2, 1] * Vm[1, j] + Y[2, 2] * Vm[2, j]
                if j == 1:  # orthogonal to the first column, exactly
                    dot = x0 * Um[0, 0] + x1 * Um[1, 0] + x2 * Um[2, 0]
                    x0 -= dot * Um[0, 0]
                    x1 -= dot * Um[1, 0]
                    x2 -= dot * Um[2, 0]
                nrm = np.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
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
            c = w1[t] * sign[k] / 3.0
            P = out[t]
            for i in range(12):
                for j in range(12):
                    P[i, j] = 0.0
            # the six pair modes
            for kk in range(3):
                i, j = (kk + 1) % 3, (kk + 2) % 3
                for sgn in (1.0, -1.0):
                    lam = (
                        -sgn * s[kk] * c
                    )  # c * eigenvalue: -s_k for the sum, +s_k for the difference
                    if lam <= 0.0:
                        continue
                    for e in range(3):
                        for cpt in range(3):
                            dm[e, cpt] = r2 * (Um[e, i] * Vm[cpt, j] + sgn * Um[e, j] * Vm[cpt, i])
                    for slot in range(4):
                        for cpt in range(3):
                            g[slot * 3 + cpt] = (
                                tq[slot, 0] * dm[0, cpt]
                                + tq[slot, 1] * dm[1, cpt]
                                + tq[slot, 2] * dm[2, cpt]
                            )
                    for ii in range(12):
                        gi = lam * g[ii]
                        for jj in range(12):
                            P[ii, jj] += gi * g[jj]
            # the three diagonal modes
            A[0, 0] = 0.0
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
                for slot in range(4):
                    for cpt in range(3):
                        g[slot * 3 + cpt] = (
                            tq[slot, 0] * dm[0, cpt]
                            + tq[slot, 1] * dm[1, cpt]
                            + tq[slot, 2] * dm[2, cpt]
                        )
                for ii in range(12):
                    gi = lam * g[ii]
                    for jj in range(12):
                        P[ii, jj] += gi * g[jj]

    @njit(cache=True)
    def _scatter(tv, kind, lf, Eh, gr, d2, w1, slot, Hd, cols, g, t0):
        """Adds the element matrices of the simplices t0 .. t0 + len(Eh) - 1 to the block
        slots of their free vertices: Eh[c] (12 x 12, the curvature part) plus d2 g g^T; and
        w1 g to the gradient. lf: local id of a free vertex of the system, -1 otherwise."""
        for c in range(Eh.shape[0]):
            t = t0 + c
            kd = kind[t]
            w = d2[t]
            for i in range(4):
                r = lf[tv[t, i]]
                if r < 0:
                    continue
                for p in range(3):
                    g[3 * r + p] += w1[t] * gr[t, i, p]
                for j in range(4):
                    q = lf[tv[t, j]]
                    if q < 0:
                        continue
                    s = slot[kd, i, j]
                    cols[r, s] = q
                    for p in range(3):
                        gi = w * gr[t, i, p]
                        for e in range(3):
                            Hd[r, s, p, e] += Eh[c, 3 * i + p, 3 * j + e] + gi * gr[t, j, e]

    @njit(cache=True)
    def _tet_grad(U, a, b, c, d, k, edge0, sign, g):
        """g (4 x 3) = the gradient of the volume of the tetrahedron of kind k on the vertices
        a, b, c, d with respect to their displacements: Mesh3.vols_grads, operation for
        operation."""
        ab0 = edge0[k, 0, 0] + (U[b, 0] - U[a, 0])
        ab1 = edge0[k, 0, 1] + (U[b, 1] - U[a, 1])
        ab2 = edge0[k, 0, 2] + (U[b, 2] - U[a, 2])
        ac0 = edge0[k, 1, 0] + (U[c, 0] - U[a, 0])
        ac1 = edge0[k, 1, 1] + (U[c, 1] - U[a, 1])
        ac2 = edge0[k, 1, 2] + (U[c, 2] - U[a, 2])
        ad0 = edge0[k, 2, 0] + (U[d, 0] - U[a, 0])
        ad1 = edge0[k, 2, 1] + (U[d, 1] - U[a, 1])
        ad2 = edge0[k, 2, 2] + (U[d, 2] - U[a, 2])
        cf = sign[k] / 6.0
        g[1, 0] = cf * (ac1 * ad2 - ac2 * ad1)
        g[1, 1] = cf * (ac2 * ad0 - ac0 * ad2)
        g[1, 2] = cf * (ac0 * ad1 - ac1 * ad0)
        g[2, 0] = cf * (ad1 * ab2 - ad2 * ab1)
        g[2, 1] = cf * (ad2 * ab0 - ad0 * ab2)
        g[2, 2] = cf * (ad0 * ab1 - ad1 * ab0)
        g[3, 0] = cf * (ab1 * ac2 - ab2 * ac1)
        g[3, 1] = cf * (ab2 * ac0 - ab0 * ac2)
        g[3, 2] = cf * (ab0 * ac1 - ab1 * ac0)
        for p in range(3):
            g[0, p] = -((g[1, p] + g[2, p]) + g[3, p])

    @njit(cache=True)
    def _wide_grad(U, U_in, off, tv, kind, w1, settled, fixed, edge0, sign, G, cand):
        """The gradient of the merit on the vertices that move at this Newton step, for the
        wide form (widen). G (n x 3) and cand (n) come in as zeros. G becomes the pull of the
        data term, U - U_in, plus the barrier's forces w1[t] * grad V_t of the active simplices
        tv, kind, on every vertex that moves, and stays 0 on the others. A vertex moves when it
        is neither fixed nor settled (a settled vertex is not an unknown of the system).
        cand[v] becomes True where G[v] can be non-zero. off[v]: U[v] differs from U_in[v]."""
        g = np.empty((4, 3))
        for t in range(tv.shape[0]):
            _tet_grad(U, tv[t, 0], tv[t, 1], tv[t, 2], tv[t, 3], kind[t], edge0, sign, g)
            for i in range(4):
                v = tv[t, i]
                cand[v] = True
                for p in range(3):
                    G[v, p] += w1[t] * g[i, p]
        for v in range(cand.size):
            if fixed[v] or settled[v]:
                if cand[v]:
                    cand[v] = False
                    for p in range(3):
                        G[v, p] = 0.0
            elif off[v]:
                cand[v] = True
                for p in range(3):
                    G[v, p] += U[v, p] - U_in[v, p]

    @njit(cache=True)
    def _wide_scan(
        U, G, vol, cand, settled, fixed, theta, s_hat, tau, D, H, W, tet_off, edge0, sign
    ):
        """The tetrahedra outside the barrier's range (slack vol - tau at least s_hat) that the
        step -G would compress by more than theta times their slack, to first order: with
        q = grad V . G, those with q > theta * slack. Returns their ids, ascending, and the
        weights (q / (theta * slack) - 1) / |grad V|^2: alone in the Newton model, a simplex
        with that weight on its row gives up theta times its slack at the full step. Only the
        cells with a corner in cand are looked at (G is 0 on every other vertex, and so is q);
        a tetrahedron whose four vertices are all settled or fixed is left out, as it is left
        out of the system. The dot products are added as in _dot3, vertex by vertex."""
        hw, hw1, w1 = H * W, (H - 1) * (W - 1), W - 1
        mark = np.zeros((D - 1) * hw1, dtype=np.bool_)
        nm = 0
        for v in range(cand.size):
            if not cand[v]:
                continue
            z = v // hw
            rem = v - z * hw
            y = rem // W
            x = rem - y * W
            for dz in range(2):
                cz = z - dz
                if cz < 0 or cz >= D - 1:
                    continue
                for dy in range(2):
                    cy = y - dy
                    if cy < 0 or cy >= H - 1:
                        continue
                    for dx in range(2):
                        cx = x - dx
                        if cx < 0 or cx >= W - 1:
                            continue
                        cell = (cz * (H - 1) + cy) * w1 + cx
                        if not mark[cell]:
                            mark[cell] = True
                            nm += 1
        # ponytail: room for every tetrahedron of the marked cells (96 bytes a cell, for the
        # length of this call); count first if that is ever too much
        ids = np.empty(6 * nm, dtype=np.int64)
        ws = np.empty(6 * nm)
        g = np.empty((4, 3))
        m = 0
        for cell in range(mark.size):
            if not mark[cell]:
                continue
            cz = cell // hw1
            rem = cell - cz * hw1
            cy = rem // w1
            v0 = cz * hw + cy * W + (rem - cy * w1)
            for k in range(6):
                t = cell * 6 + k
                s = vol[t] - tau
                if s < s_hat:
                    continue  # inside the range: the barrier has it
                a = v0 + tet_off[k, 0]
                b = v0 + tet_off[k, 1]
                c = v0 + tet_off[k, 2]
                d = v0 + tet_off[k, 3]
                if (
                    (settled[a] or fixed[a])
                    and (settled[b] or fixed[b])
                    and (settled[c] or fixed[c])
                    and (settled[d] or fixed[d])
                ):
                    continue
                _tet_grad(U, a, b, c, d, k, edge0, sign, g)
                q = (g[0, 0] * G[a, 0] + g[0, 2] * G[a, 2]) + g[0, 1] * G[a, 1]
                q += (g[1, 0] * G[b, 0] + g[1, 2] * G[b, 2]) + g[1, 1] * G[b, 1]
                q += (g[2, 0] * G[c, 0] + g[2, 2] * G[c, 2]) + g[2, 1] * G[c, 1]
                q += (g[3, 0] * G[d, 0] + g[3, 2] * G[d, 2]) + g[3, 1] * G[d, 1]
                if q > theta * s:
                    gg = (g[0, 0] * g[0, 0] + g[0, 2] * g[0, 2]) + g[0, 1] * g[0, 1]
                    gg += (g[1, 0] * g[1, 0] + g[1, 2] * g[1, 2]) + g[1, 1] * g[1, 1]
                    gg += (g[2, 0] * g[2, 0] + g[2, 2] * g[2, 2]) + g[2, 1] * g[2, 1]
                    gg += (g[3, 0] * g[3, 0] + g[3, 2] * g[3, 2]) + g[3, 1] * g[3, 1]
                    ids[m] = t
                    ws[m] = (q / (theta * s) - 1.0) / max(gg, 1e-300)
                    m += 1
        return ids[:m].copy(), ws[:m].copy()

    @njit(cache=True)
    def _inflate_lazy(u, d, alpha, ut, ch, s_lim, tau, D, H, W, tet_off, edge0, sign):
        """_inflate_loop with no value kept per simplex (no vol, no v_try). A trial value v
        objects when v - tau < min(value at u - tau, s_lim); the value at u is computed only
        when v - tau < s_lim, since otherwise nothing can object."""
        n = u.shape[0]
        hw, row, plane = H * W, W - 1, (H - 1) * (W - 1)
        ncell = (D - 1) * plane
        mark_v = np.zeros(n, dtype=np.bool_)
        mark_c = np.zeros(ncell, dtype=np.bool_)
        cells = np.empty(min(8 * ch.size, ncell), dtype=np.int64)
        cur = ch.copy()
        nxt = np.empty(ch.size, dtype=np.int64)
        ncur = cur.size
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
                for k in range(6):
                    a, b = v0 + tet_off[k, 0], v0 + tet_off[k, 1]
                    cc, dd = v0 + tet_off[k, 2], v0 + tet_off[k, 3]
                    v = _tet_vol(ut, a, b, cc, dd, k, edge0, sign)
                    if v - tau < s_lim:
                        lim = _tet_vol(u, a, b, cc, dd, k, edge0, sign) - tau
                        if s_lim < lim:
                            lim = s_lim
                        if v - tau < lim:
                            for w in (a, b, cc, dd):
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
    def _min_vol(U, D, H, W, tet_off, edge0, sign):
        """The smallest simplex volume of the whole mesh under U, with no array."""
        hw, row, plane = H * W, W - 1, (H - 1) * (W - 1)
        best = np.inf
        for c in range((D - 1) * plane):
            cz = c // plane
            rem = c - cz * plane
            cy = rem // row
            v0 = cz * hw + cy * W + (rem - cy * row)
            for k in range(6):
                v = _tet_vol(
                    U, v0 + tet_off[k, 0], v0 + tet_off[k, 1], v0 + tet_off[k, 2],
                    v0 + tet_off[k, 3], k, edge0, sign,
                )  # fmt: skip
                if v < best:
                    best = v
        return best

    # Kernels of the cell element (MeshCell), ported from tets_trial/cell_kernels.py. The
    # order of the operations is what makes every compiled form of a value give the same bits.
    # T is the tuple of tables of MeshCell._tables (the index of each entry is its place there).

    @njit(cache=True)
    def _kval(U, v0, q, off, T):
        """The value of kind q of the cell with base vertex v0 under the displacement U."""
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
        determinants are formed once for the cell (each by the operations of _kval)."""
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
        """out[rows] = the values of the simplices tv[rows] of kinds kind[rows] (rows
        ascending). A run of rows that is one whole cell (its kinds 0 .. nq-1 in order) is
        done by _cell_vals."""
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
        """out[ids] = the values of the simplices with these ids (ascending); a run of ids
        that is one whole cell is done by _cell_vals."""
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
        """va[r] and gr[r] (8 x 3): the value of each simplex and its gradient with respect to
        the displacements of the 8 corners of its cell (zero on a corner the kind does not
        use), operation for operation as MeshCell.vols_grads."""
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
    def _csimplices(tid, H, W, nq, kind_off, tv, kind):
        """tv[i] (8 vertex ids) and kind[i] of the simplex tid[i], with no temporary array."""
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
    def _uf_number(parent, vlab, tlab):
        """The end of _uf_tv and _uf_cells: number the components of `parent` by their lowest
        vertex into vlab, and turn the root ids in tlab into labels. Returns the count."""
        nA = parent.size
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
        for i in range(tlab.size):
            r = tlab[i]
            tlab[i] = vlab[r] if r >= 0 else vlab[nA - 1]
        return count

    @njit(cache=True)
    def _uf_tv(tv, la, nA, vlab, tlab):
        """_uf_labels read straight from the vertex table: la[v] is the local id of a moving
        vertex (-1: it does not move). The same unions in the same order, so the same labels;
        tlab[i] is the label of simplex i (of the last moving vertex when none of its vertices
        moves, as regions has it). Returns the number of components."""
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
        return _uf_number(parent, vlab, tlab)

    @njit(cache=True)
    def _uf_cells(cells, H, W, off, kc, la, nA, vlab, tlab):
        """_uf_tv on every condition of the cells `cells` (ascending ids), read from the cells:
        tlab holds nq labels a cell, in the order of the kinds; kc[q, j] is the corner in slot
        j of kind q. For a table with a kind that uses all 8 corners (MeshCell.full) the
        labels are those of _uf_tv: the union attaches the larger root to the smaller, so a
        component's root is its lowest vertex and the labels depend on the partition alone;
        that kind joins all moving corners of its cell, which is the union made here, and no
        kind joins more."""
        nq = kc.shape[0]
        hw1, w1, hw = (H - 1) * (W - 1), W - 1, H * W
        parent = np.arange(nA)
        l8 = np.empty(8, dtype=np.int64)
        for ic in range(cells.size):
            cell = cells[ic]
            cz = cell // hw1
            rem = cell - cz * hw1
            cy = rem // w1
            v0 = cz * hw + cy * W + (rem - cy * w1)
            rc = -1
            for c in range(8):
                t = la[v0 + off[c]]
                l8[c] = t
                if t > rc:
                    rc = t
            base = ic * nq
            for q in range(nq):
                r = -1
                for j in range(8):
                    t = l8[kc[q, j]]
                    if t > r:
                        r = t
                tlab[base + q] = r
            if rc < 0:
                continue
            for c in range(8):
                t = l8[c]
                if t < 0 or t == rc:
                    continue
                a = t
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                b = rc
                while parent[b] != b:
                    parent[b] = parent[parent[b]]
                    b = parent[b]
                if a != b:
                    parent[max(a, b)] = min(a, b)
        return _uf_number(parent, vlab, tlab)

    @njit(cache=True)
    def _add_mode(lam, dm, tq, cn, nc, P, gv):
        """P += lam g g^T for the mode dm (3 x 3, in the member's Y) mapped to its corners."""
        for a in range(nc):
            for cpt in range(3):
                gv[3 * a + cpt] = (
                    tq[a, 0] * dm[0, cpt] + tq[a, 1] * dm[1, cpt] + tq[a, 2] * dm[2, cpt]
                )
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
        c * Hess det(Y), mapped to the member's corners cn by tq: the body of _psd_curv for
        a member's own Y and corner map."""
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
            if not nrm > 0.0:  # a member of rank below 2: no term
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
                c1 += g * (
                    _d3(qq, z, ee, y, ee, x) + _d3(ee, z, qq, y, ee, x) + _d3(ee, z, ee, y, qq, x)
                )
                c2 += g * (
                    _d3(qq, z, qq, y, ee, x) + _d3(qq, z, ee, y, qq, x) + _d3(ee, z, qq, y, qq, x)
                )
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
    def _band_bounds(tv, kind, koff0, H, W, nth):
        """nth + 1 ascending bounds of vertex layers along y, from 0 to H: band c owns the
        vertices of the layers lo[c] .. lo[c + 1] - 1. The bands hold about the same number of
        the conditions, each counted in the layer of its cell. They shape the load only:
        _cassemble_bands gives the same bits for any ascending bounds from 0 to H."""
        hw = H * W
        m = tv.shape[0]
        cnt = np.zeros(H, dtype=np.int64)
        for t in range(m):
            cnt[((tv[t, 0] - koff0[kind[t]]) % hw) // W] += 1
        lo = np.empty(nth + 1, dtype=np.int64)
        lo[0] = 0
        c = 1
        run = 0
        for y in range(H):
            run += cnt[y]
            while c < nth and run * nth >= c * m:
                lo[c] = y + 1
                c += 1
        while c <= nth:
            lo[c] = H
            c += 1
        return lo

    @njit(parallel=True, cache=True)
    def _cassemble_bands(U, tv, kind, lf, gr, d2, w1, slot8, Hd, cols, g, off, koff0, T, lo, H, W):
        """For every active condition: its curvature term (_kind_psd) plus d2 g g^T into the
        block slots of its free corners, and w1 g into the gradient (_psd_curv and _scatter in
        one pass). lf: local id of a free vertex of the system, -1 otherwise.
        Its bits depend neither on the bounds lo nor on the thread count: a row (a vertex)
        belongs to exactly one band, so one thread makes every sum into it, over the conditions
        in ascending order, as the serial scatter does (a condition adds at most one term to an
        entry). _kind_psd is a pure function of its inputs, so a condition whose cell lies across
        two bands gives both the same block, and each band keeps only the rows of its layers."""
        KU_PTR, KU_C = T[6], T[7]
        m = tv.shape[0]
        hw = H * W
        for c in prange(lo.size - 1):  # band c, its own scratch; it may hold no layer
            y0, y1 = lo[c], lo[c + 1]
            if y1 > y0:
                P = np.empty((24, 24))  # a block's entries outside its kind are not read
                Y = np.empty((3, 3))
                G = np.empty((3, 3))
                Vm = np.empty((3, 3))
                Um = np.empty((3, 3))
                A = np.empty((3, 3))
                Z = np.empty((3, 3))
                s = np.empty(3)
                dm = np.empty((3, 3))
                gv = np.empty(18)
                for t in range(m):  # every condition, in ascending order
                    q = kind[t]
                    v0 = tv[t, 0] - koff0[q]
                    cy = (v0 % hw) // W  # the y layer of the cell: its vertices are in cy, cy + 1
                    if cy + 1 < y0 or cy >= y1:
                        continue
                    _kind_psd(U, v0, q, w1[t], off, T, P, Y, G, Vm, Um, A, Z, s, dm, gv)
                    w = d2[t]
                    for ii in range(KU_PTR[q], KU_PTR[q + 1]):
                        ci = KU_C[ii]
                        vy = cy + ((ci >> 1) & 1)
                        if vy < y0 or vy >= y1:  # the row of another band
                            continue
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
    def _chunk_bounds(n, k):
        """k + 1 ascending bounds from 0 to n: chunk i is [(i * n) // k, ((i + 1) * n) // k)."""
        b = np.empty(k + 1, dtype=np.int64)
        for i in range(k + 1):
            b[i] = (i * n) // k
        return b

    @njit(parallel=True, cache=True)
    def _cvals_rows_threads(U, tv, kind, rows, out, off, koff0, T, nth):
        """_cvals_rows (its arguments, then nth) on nth chunks of rows. An inner bound moves
        forward to the next row of kind 0, so a whole cell stays in one chunk (the bits do not
        depend on it). Chunks write disjoint rows of out; an empty chunk is allowed."""
        n = rows.size
        b = _chunk_bounds(n, nth)
        for c in range(1, nth):
            if b[c] < b[c - 1]:
                b[c] = b[c - 1]
            while b[c] < n and kind[rows[b[c]]] != 0:
                b[c] += 1
        for c in prange(nth):
            _cvals_rows(U, tv, kind, rows[b[c] : b[c + 1]], out, off, koff0, T)

    @njit(parallel=True, cache=True)
    def _cvals_ids_threads(U, ids, out, H, W, nq, off, T, nth):
        """_cvals_ids (its arguments, then nth) on nth chunks of ids, each inner bound moved
        forward to the next id that starts a cell (id % nq == 0)."""
        n = ids.size
        b = _chunk_bounds(n, nth)
        for c in range(1, nth):
            if b[c] < b[c - 1]:
                b[c] = b[c - 1]
            while b[c] < n and ids[b[c]] % nq != 0:
                b[c] += 1
        for c in prange(nth):
            _cvals_ids(U, ids[b[c] : b[c + 1]], out, H, W, nq, off, T)

    @njit(parallel=True, cache=True)
    def _cgrads_threads(U, tv, kind, va, gr, off, koff0, T, nth):
        """_cgrads (its arguments, then nth) on nth chunks of rows (disjoint rows of va, gr)."""
        b = _chunk_bounds(tv.shape[0], nth)
        for c in prange(nth):
            a, e = b[c], b[c + 1]
            _cgrads(U, tv[a:e], kind[a:e], va[a:e], gr[a:e], off, koff0, T)

    @njit(parallel=True, cache=True)
    def _csimplices_threads(tid, H, W, nq, kind_off, tv, kind, nth):
        """_csimplices (its arguments, then nth) on nth chunks of ids (disjoint rows of tv, kind)."""
        b = _chunk_bounds(tid.size, nth)
        for c in prange(nth):
            a, e = b[c], b[c + 1]
            _csimplices(tid[a:e], H, W, nq, kind_off, tv[a:e], kind[a:e])

    @njit(parallel=True, cache=True)
    def _crefused_threads(U0, U1, tv, kind, tlab, s_old, keep, kmax, out, off, koff0, T, nth):
        """_crefused (its arguments, then nth) on nth chunks of simplices. Each chunk takes its
        maximum per region into its own row of part, int8: a count is at most kmax, which must
        be at most 127 (the caller passes SKIP_MAX = 30). Then one serial pass raises out to
        those maxima: from an out >= 0 (the only caller passes zeros), the same out as
        _crefused on all the simplices."""
        b = _chunk_bounds(tv.shape[0], nth)
        part = np.zeros((nth, out.size), dtype=np.int8)
        for c in prange(nth):
            a, e = b[c], b[c + 1]
            _crefused(
                U0, U1, tv[a:e], kind[a:e], tlab[a:e], s_old[a:e], keep, kmax, part[c],
                off, koff0, T,
            )  # fmt: skip
        for c in range(nth):
            for r in range(out.size):
                if part[c, r] > out[r]:
                    out[r] = part[c, r]

    @njit(parallel=True, cache=True)
    def _cinflate_loop_threads(u, d, alpha, ut, ch, s_lim, tau, D, H, W, off, T, nth):
        """_inflate_loop of fsp_tets_c.py (the start that keeps nothing per simplex) for the
        kinds of a cell, the scan of a round on nth chunks of its cells. A round scans the cells
        around its vertices (the vertices ch first; every cell when a round holds more than half
        the vertices). A kind objects when its slack at the trial point ut (from _cell_vals) is
        below s_lim and below its slack at u (formed only then); its corners with alpha above 0
        are marked, each marked vertex has its alpha halved (0 below 1e-9) and its ut set to
        u + alpha d, and the marked vertices are the next round, until no kind objects.
        Its bits do not depend on nth or the thread count. In a scan u, ut and alpha are only
        read, so on the threads each cell of the round gets the 8-bit mask of the corners an
        objecting kind of it would mark (bit o: corner o); then one thread marks them, cell by
        cell in order and corner by corner, each vertex once. The set of marked vertices alone
        decides alpha, ut and the next round's cells (the order of the marks only orders that
        list)."""
        K_PTR, KU_PTR, KU_C = T[2], T[6], T[7]
        nq = K_PTR.size - 1
        ne = T[0].shape[0]
        n = u.shape[0]
        hw, row, plane = H * W, W - 1, (H - 1) * (W - 1)
        ncell = (D - 1) * plane
        mark_v = np.zeros(n, dtype=np.bool_)
        mark_c = np.zeros(ncell, dtype=np.bool_)
        cells = np.empty(min(8 * ch.size, ncell), dtype=np.int64)
        obj = np.empty(cells.size, dtype=np.uint8)  # a round has at most cells.size cells
        cur = ch.copy()
        nxt = np.empty(ch.size, dtype=np.int64)
        ncur = cur.size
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
            b = _chunk_bounds(nc, nth)
            for k in prange(nth):  # chunk k of the round's cells, its own scratch; may be empty
                E = np.empty((ne, 3))
                dets = np.empty(64 + (ne - 12) // 3)
                vals = np.empty(nq)
                for i in range(b[k], b[k + 1]):
                    c = i if everything else cells[i]
                    cz = c // plane
                    rem = c - cz * plane
                    cy = rem // row
                    v0 = cz * hw + cy * W + (rem - cy * row)
                    _cell_vals(ut, v0, off, T, E, dets, vals)
                    bits = 0
                    for q in range(nq):
                        v = vals[q]
                        if v - tau < s_lim:  # else it cannot object
                            lim = _kval(u, v0, q, off, T) - tau
                            if s_lim < lim:
                                lim = s_lim
                            if v - tau < lim:
                                for jj in range(KU_PTR[q], KU_PTR[q + 1]):
                                    cn = KU_C[jj]
                                    if alpha[v0 + off[cn]] > 0.0:
                                        bits |= 1 << cn
                    obj[i] = bits
            nn = 0
            for i in range(nc):  # the marks, cell by cell in order, corner by corner
                if everything:
                    c = i
                else:
                    c = cells[i]
                    mark_c[c] = False
                if obj[i] == 0:
                    continue
                cz = c // plane
                rem = c - cz * plane
                cy = rem // row
                v0 = cz * hw + cy * W + (rem - cy * row)
                for o in range(8):
                    if (obj[i] >> o) & 1:
                        w = v0 + off[o]
                        if not mark_v[w]:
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


class Mesh3:
    """Vertex / cell / tet indexing of a (D, H, W) grid, with nothing stored per tet.
    Vertex id = z*H*W + y*W + x; displacements are (n, 3) arrays in (z, y, x) component
    order; cell id = (cz*(H-1) + cy)*(W-1) + cx; tet id = cell*6 + kind."""

    dim, nv, rest, s_hat = 3, 4, 1 / 6, 0.05
    tol = 1e-3  # default stopping tolerance in 3D (gate G2 of the note)
    refine = 2  # default refining trials in 3D (gate G3 of the note)
    hold = 0.1  # a tenth of tol in 3D (gate G5 of the note)
    mg = 12  # iterations of the multigrid CG for large parts in 3D (gate G10 of the note); 0: off
    wide = 0.0  # theta of the wide form of the Newton system; 0: off (not gated as a default)
    near = 1e-6  # slack under which the solve is completed on a simplex (the stall study); 0: off
    pairs = PAIRS
    _cflag = None  # bool per cell, all False between calls of touching

    def __init__(self, shape):
        D, H, W = shape
        self.shape, self.n = shape, D * H * W
        self.n_simp = 6 * (D - 1) * (H - 1) * (W - 1)
        off = np.array([((i >> 2) & 1) * H * W + ((i >> 1) & 1) * W + (i & 1) for i in range(8)])
        self.tet_off = off[TETS]  # (6, 4): vertex offsets from the cell's base vertex
        # block slots of the compiled assembly (assemble_slots): the vertices that can share a
        # tet with a vertex differ from it by one of 15 ids, ascending in slot_off
        d = (
            self.tet_off[:, None, :] - self.tet_off[:, :, None]
        ).ravel()  # id of corner j less corner i
        self.slot_off = np.unique(d)
        assert self.n_simp == 0 or self.slot_off.size == 15
        self.slot = np.searchsorted(self.slot_off, d).reshape(6, 4, 4)

    def simplices(self, tid):
        """(m, 4) vertex ids and (m,) kinds (0..5) of the tets with these ids."""
        D, H, W = self.shape
        cell, kind = np.divmod(np.asarray(tid), 6)
        cz, rem = np.divmod(cell, (H - 1) * (W - 1))
        cy, cx = np.divmod(rem, W - 1)
        return (cz * (H * W) + cy * W + cx)[:, None] + self.tet_off[kind], kind

    def touching(self, verts):
        """Sorted ids of all tets of the cells that have a corner in `verts`. Cost ~ len(verts)."""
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
        return (cells[:, None] * 6 + np.arange(6)[None, :]).ravel()

    def chunks(self, verts, size=3_000_000):
        """Ids of the tets touching `verts`, in chunks. When most vertices are listed (the
        first inflation pass) that is every tet, and no id list is built."""
        if 2 * len(verts) > self.n:
            for a in range(0, self.n_simp, size):
                yield np.arange(a, min(self.n_simp, a + size))
        else:
            tid = self.touching(verts)
            for a in range(0, len(tid), size):
                yield tid[a : a + size]

    def edges(self, U, tv, kind):
        """Edge vectors AB, AC, AD of the tets under the displacement U: the rest edge plus the
        displacement difference (no vertex positions are formed)."""
        ua = U[tv[:, 0]]
        return (
            EDGE0[kind, 0] + (U[tv[:, 1]] - ua),
            EDGE0[kind, 1] + (U[tv[:, 2]] - ua),
            EDGE0[kind, 2] + (U[tv[:, 3]] - ua),
        )

    def vols(self, U, tv, kind):
        ab, ac, ad = self.edges(U, tv, kind)
        return SIGN[kind] * _dot3(ab, np.cross(ac, ad)) / 6.0

    def vols_grads(self, U, tv, kind):
        """Volumes (m,) and their gradients w.r.t. the 4 vertices (m, 4, 3)."""
        ab, ac, ad = self.edges(U, tv, kind)
        c_cd = np.cross(ac, ad)
        v = SIGN[kind] * _dot3(ab, c_cd) / 6.0
        c = (SIGN[kind] / 6.0)[:, None]
        gb, gc, gd = c * c_cd, c * np.cross(ad, ab), c * np.cross(ab, ac)
        return v, np.stack([-(gb + gc + gd), gb, gc, gd], 1)

    def vols_hess(self, U, tv, kind):
        """Hessians (m, 12, 12) of the volumes w.r.t. the displacement components of their
        own 4 vertices; index = slot * 3 + component. The volume is cubic, so the Hessian is
        linear in the edge vectors: w.r.t. (AB, AC, AD) it has skew blocks +-c [edge]x, mapped
        to the vertices by the chain rule of `vols_grads` (vertex 0 carries minus the sum)."""
        e1, e2, e3 = self.edges(U, tv, kind)
        c = (SIGN[kind] / 6.0)[:, None, None]
        z = np.zeros(len(kind))

        def skew(a):
            return np.stack(
                [z, -a[:, 2], a[:, 1], a[:, 2], z, -a[:, 0], -a[:, 1], a[:, 0], z], 1
            ).reshape(-1, 3, 3)

        s1, s2, s3 = skew(e1), skew(e2), skew(e3)
        o = np.zeros_like(s1)
        E = np.block([[o, -c * s3, c * s2], [c * s3, o, -c * s1], [-c * s2, c * s1, o]])
        K = np.kron(TRANS, np.eye(3))  # (12, 9): vertex displacements -> edge vectors
        return K @ E @ K.T


# 2D: four triangles per cell, one at each corner, made of the corner and its two neighbours.
# kind = 2*iy + ix = the corner the triangle sits at; rest edges (to the x- and y-neighbour)
# in (y, x) order; SIGN2 makes every rest area +1/2.
SIGN2 = np.array([1.0, -1.0, -1.0, 1.0])
EDGE02 = np.array(
    [
        [[0.0, 1.0 - 2 * (c & 1)], [1.0 - 2 * (c >> 1), 0.0]]  # (4, 2, 2): [ex, ey] as (y, x)
        for c in range(4)
    ]
)


class Mesh2:
    """Vertex / cell / triangle indexing of an (H, W) grid, with nothing stored per triangle.
    Vertex id = y*W + x; displacements are (n, 2) arrays in (y, x) component order;
    cell id = cy*(W-1) + cx; simplex id = cell*4 + kind."""

    dim, nv, rest, s_hat = 2, 3, 0.5, 0.15
    tol = 1e-5  # kept: 1e-3 did not meet the rule on the 40 2D cases (gate G2-2D of the note)
    refine = 0  # not gated in 2D yet, so unchanged
    hold = 0.0  # not gated in 2D yet, so off
    pairs = [(0, 1), (0, 2), (1, 2)]
    _hess = None
    _cflag = None  # bool per cell, all False between calls of touching

    def __init__(self, shape):
        H, W = shape
        self.shape, self.n = shape, H * W
        self.n_simp = 4 * (H - 1) * (W - 1)
        self.tri_off = np.array(
            [
                [(c >> 1) * W + (c & 1), (c >> 1) * W + 1 - (c & 1), (1 - (c >> 1)) * W + (c & 1)]
                for c in range(4)
            ]
        )  # (4, 3): corner, x-neighbour, y-neighbour offsets from the cell's base vertex

    def simplices(self, tid):
        """(m, 3) vertex ids and (m,) kinds (0..3) of the triangles with these ids."""
        H, W = self.shape
        cell, kind = np.divmod(np.asarray(tid), 4)
        cy, cx = np.divmod(cell, W - 1)
        return (cy * W + cx)[:, None] + self.tri_off[kind], kind

    def touching(self, verts):
        """Sorted ids of all triangles of the cells that have a corner in `verts`."""
        H, W = self.shape
        y, x = np.divmod(np.asarray(verts, dtype=np.int64), W)
        cells = []
        for i in range(4):
            cy, cx = y - ((i >> 1) & 1), x - (i & 1)
            ok = (cy >= 0) & (cy < H - 1) & (cx >= 0) & (cx < W - 1)
            cells.append(cy[ok] * (W - 1) + cx[ok])
        flag = self._cflag
        if flag is None:
            flag = self._cflag = np.zeros((H - 1) * (W - 1), dtype=bool)
        flag[np.concatenate(cells)] = True
        cells = np.flatnonzero(flag)
        flag[cells] = False
        return (cells[:, None] * 4 + np.arange(4)[None, :]).ravel()

    chunks = Mesh3.chunks

    def edges(self, U, tv, kind):
        ua = U[tv[:, 0]]
        return EDGE02[kind, 0] + (U[tv[:, 1]] - ua), EDGE02[kind, 1] + (U[tv[:, 2]] - ua)

    def vols(self, U, tv, kind):
        ex, ey = self.edges(U, tv, kind)
        return SIGN2[kind] * 0.5 * (ex[:, 1] * ey[:, 0] - ex[:, 0] * ey[:, 1])

    def vols_grads(self, U, tv, kind):
        """Areas (m,) and their gradients w.r.t. the 3 vertices (m, 3, 2), (y, x) order."""
        ex, ey = self.edges(U, tv, kind)
        h = (SIGN2[kind] * 0.5)[:, None]
        v = SIGN2[kind] * 0.5 * (ex[:, 1] * ey[:, 0] - ex[:, 0] * ey[:, 1])
        gb = h * np.stack([-ey[:, 1], ey[:, 0]], 1)
        gc = h * np.stack([ex[:, 1], -ex[:, 0]], 1)
        return v, np.stack([-(gb + gc), gb, gc], 1)

    def vols_hess(self, U, tv, kind):
        """Hessians (m, 6, 6) of the areas w.r.t. the displacement components of their own 3
        vertices; index = slot * 2 + component. The area is quadratic, so each kind has one
        constant matrix, read off the (affine) gradient: column j = grad(e_j) - grad(0)."""
        if self._hess is None:
            tri = np.tile([0, 1, 2], (4, 1))
            kk = np.arange(4)
            g0 = self.vols_grads(np.zeros((3, 2)), tri, kk)[1].reshape(4, 6)
            cols = []
            for j in range(6):
                U1 = np.zeros((3, 2))
                U1[j // 2, j % 2] = 1.0
                cols.append(self.vols_grads(U1, tri, kk)[1].reshape(4, 6) - g0)
            Mesh2._hess = np.stack(cols, 2)  # (4, 6, 6)
        return self._hess[kind]


# 3D, all tests: 35 conditions a cell. A condition is a list of members (w, (e1, e2, e3)), edges
# by index into one list of corner pairs (a, b) = the vector from corner a to corner b; its value
# is the sum of w * det(e1, e2, e3) / 6, which is 1/6 on the undeformed cell.
_ZE = [(2 * cy + cx, 4 + 2 * cy + cx) for cy in (0, 1) for cx in (0, 1)]  # edges 0..3, along z
_YE = [(4 * cz + cx, 4 * cz + 2 + cx) for cz in (0, 1) for cx in (0, 1)]  # edges 4..7, along y
_XE = [(4 * cz + 2 * cy, 4 * cz + 2 * cy + 1) for cz in (0, 1) for cy in (0, 1)]  # 8..11, along x
_CENTRAL = [(1, 2, 4, 7), (0, 3, 5, 6)]  # the two tetrahedra of the cell's centre


def cell_conditions(which):
    """(conds, edges) of the conditions of a cell: 'all' = the 27 Bernstein coefficients of the
    cell's Jacobian (C order of lz, ly, lx), the six tetrahedra of TETS, the central pair;
    'six' = the six of TETS alone. Each central tetrahedron adds its own three edges, from its
    first corner, to `edges` and enters with the weight 1 / det0 (+-1/2)."""
    if which not in ('all', 'six'):
        raise ValueError(f"cell_conditions: 'all' or 'six', not {which!r}")
    edges = _ZE + _YE + _XE
    six = []
    for t in TETS.tolist():
        trio = []
        for base, axis in ((0, _ZE), (4, _YE), (8, _XE)):
            hit = [i for i, (a, b) in enumerate(axis) if a in t and b in t]
            assert len(hit) == 1
            trio.append(base + hit[0])
        six.append([(1.0, tuple(trio))])
    if which == 'six':
        return six, edges
    bern = []
    for lz, ly, lx in itertools.product(range(3), repeat=3):
        mem = [
            (2 * cy + cx, 4 + 2 * cz + cx2, 8 + 2 * cz2 + cy2)
            for cz, cz2, cy, cy2, cx, cx2 in itertools.product((0, 1), repeat=6)
            if cz + cz2 == lz and cy + cy2 == ly and cx + cx2 == lx
        ]
        bern.append([(1.0 / len(mem), m) for m in mem])
    central = []
    for a, b, c, d in _CENTRAL:
        det0 = round(float(np.linalg.det(CORNER[[b, c, d]] - CORNER[a])))
        assert abs(det0) == 2
        n = len(edges)
        edges.extend([(a, b), (a, c), (a, d)])
        central.append([(1.0 / det0, (n, n + 1, n + 2))])
    return bern + six + central, edges


def _check_cell_table(table):
    """Every condition is 1/6 on the undeformed cell."""
    conds, edges = table
    rest = np.array([CORNER[b] - CORNER[a] for a, b in edges])
    for mem in conds:
        v = sum(w * np.linalg.det(rest[list(trio)]) / 6.0 for w, trio in mem)
        assert abs(v - 1 / 6) < 1e-15


CELL_ALL = cell_conditions('all')
CELL_SIX = cell_conditions('six')
assert len(CELL_ALL[0]) == 35 and len(CELL_SIX[0]) == 6
assert sum(len(m) for m in CELL_ALL[0]) == 72 and len(CELL_ALL[1]) == 18
_check_cell_table(CELL_ALL)
_check_cell_table(CELL_SIX)
assert sorted(t for mem in CELL_ALL[0][:27] for _w, t in mem) == sorted(
    itertools.product(range(4), range(4, 8), range(8, 12))
)  # each of the 64 determinants of axis edges is in exactly one coefficient


def _cell_tables(table):
    """The tuple T of 15 tables the compiled cell kernels read (the index of each is its place
    below), from a cell table (conds, edges). 0..5: edges, their rest vectors, the member
    pointer of each condition, the three edges, the weight w / 6 and the determinant index of
    each member; 6..9: the corners and edges each condition uses (pointers and lists);
    10..14: for each member M^(-1/2) of its edge Gram matrix, the orthonormal frame, its corner
    count and corners, and the weight times sqrt(det M). Explicit dtypes, C-contiguous."""
    kinds, edges = table
    EDG = np.array(edges, dtype=np.int64)
    EREST = CORNER[EDG[:, 1]] - CORNER[EDG[:, 0]]
    k_ptr, m_e, m_w, m_d = [0], [], [], []
    ku_ptr, ku_c, ke_ptr, ke_e = [0], [], [0], []
    m_minv, m_tq, m_nc, m_cn, m_c = [], [], [], [], []
    for mem in kinds:
        used, eused = set(), set()
        for w, trio in mem:
            m_e.append(trio)
            m_w.append(w / 6.0)
            m_d.append(
                16 * trio[0] + 4 * (trio[1] - 4) + (trio[2] - 8)
                if trio[0] < 12
                else 64 + (trio[0] - 12) // 3
            )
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

    def i8(a):
        return np.ascontiguousarray(np.array(a, dtype=np.int64))

    def f8(a):
        return np.ascontiguousarray(np.array(a, dtype=np.float64))

    return (
        EDG, EREST, i8(k_ptr), i8(m_e), f8(m_w), i8(m_d),  # 0..5
        i8(ku_ptr), i8(ku_c), i8(ke_ptr), i8(ke_e),  # 6..9
        f8(m_minv), f8(m_tq), i8(m_nc), i8(m_cn), f8(m_c),  # 10..14
    )  # fmt: skip


class MeshCell:
    """Vertex / cell / condition indexing of a (D, H, W) grid under the conditions of a cell
    table (CELL_ALL by default), nothing stored per condition. A condition is a "simplex" of 8
    vertex slots: a corner it does not use holds, in its slot, the id of the lowest corner it
    does use, and its gradient there is zero. Vertex id = z*H*W + y*W + x; cell id as in Mesh3;
    simplex id = cell * nq + kind."""

    dim, nv, rest = 3, 8, 1 / 6
    s_hat, tol, refine, hold = Mesh3.s_hat, Mesh3.tol, Mesh3.refine, Mesh3.hold
    mg, wide, near = Mesh3.mg, 0.0, Mesh3.near
    pairs = None
    _cflag = None  # bool per cell, all False between calls of touching

    def __init__(self, shape, table=None):
        D, H, W = shape
        if H < 3 or W < 3:
            raise ValueError(
                f"conditions='all' needs at least 3 voxels along y and x (the field has "
                f'{H} x {W}): the 27 matrix slots of a vertex would coincide'
            )
        if D * H * W >= 2**31:
            raise ValueError("conditions='all' handles fields of fewer than 2**31 voxels")
        self.table = CELL_ALL if table is None else table
        conds = self.table[0]
        self.shape, self.n, self.nq = shape, D * H * W, len(conds)
        self.n_simp = self.nq * (D - 1) * (H - 1) * (W - 1)
        self.off = np.array(
            [((i >> 2) & 1) * H * W + ((i >> 1) & 1) * W + (i & 1) for i in range(8)]
        )
        slotmap = np.empty((self.nq, 8), dtype=np.int64)
        for q, mem in enumerate(conds):
            used = {c for _w, trio in mem for g in trio for c in self.table[1][g]}
            slotmap[q] = [c if c in used else min(used) for c in range(8)]
        self.kind_off = self.off[slotmap]  # (nq, 8)
        self.kind_corner = np.ascontiguousarray(slotmap)  # corner held in slot j of kind q
        self.full = bool((slotmap == np.arange(8)).all(1).any())  # a kind uses all 8 corners
        self.koff0 = np.ascontiguousarray(self.kind_off[:, 0])
        d = (self.off[None, :] - self.off[:, None]).ravel()  # id of corner j less corner i
        self.slot_off = np.unique(d)
        assert self.slot_off.size == 27
        self.slot = np.searchsorted(self.slot_off, d).reshape(8, 8)
        self.T = _cell_tables(self.table)  # what the compiled kernels read
        self.off = np.ascontiguousarray(self.off, dtype=np.int64)

    def simplices(self, tid):
        """(m, 8) vertex ids (int32) and (m,) kinds (int8) of the simplices with these ids."""
        D, H, W = self.shape
        if COMPILED:
            tid = np.ascontiguousarray(tid, dtype=np.int64)
            tv = np.empty((tid.size, 8), dtype=np.int32)
            kind = np.empty(tid.size, dtype=np.int8)
            _csimplices_threads(
                tid, H, W, self.nq, self.kind_off, tv, kind, numba.get_num_threads()
            )
            return tv, kind
        cell, kind = np.divmod(np.asarray(tid, dtype=np.int64), self.nq)
        cz, rem = np.divmod(cell, (H - 1) * (W - 1))
        cy, cx = np.divmod(rem, W - 1)
        tv = (cz * (H * W) + cy * W + cx)[:, None] + self.kind_off[kind]
        return tv.astype(np.int32), kind.astype(np.int8)

    def touching(self, verts):
        """Sorted ids of all simplices of the cells that have a corner in `verts`."""
        D, H, W = self.shape
        flag = self._cflag
        if flag is None:
            flag = self._cflag = np.zeros((D - 1) * (H - 1) * (W - 1), dtype=bool)
        if COMPILED:
            _ctouch(np.ascontiguousarray(verts, dtype=np.int64), D, H, W, flag)
        else:
            z, rem = np.divmod(np.asarray(verts, dtype=np.int64), H * W)
            y, x = np.divmod(rem, W)
            cells = []
            for i in range(8):
                cz, cy, cx = z - ((i >> 2) & 1), y - ((i >> 1) & 1), x - (i & 1)
                ok = (cz >= 0) & (cz < D - 1) & (cy >= 0) & (cy < H - 1) & (cx >= 0) & (cx < W - 1)
                cells.append((cz[ok] * (H - 1) + cy[ok]) * (W - 1) + cx[ok])
            flag[np.concatenate(cells)] = True
        cells = np.flatnonzero(flag)
        flag[cells] = False
        return (cells[:, None] * self.nq + np.arange(self.nq)[None, :]).ravel()

    chunks = Mesh3.chunks

    def _edge(self, P, g):
        a, b = self.table[1][g]
        return (CORNER[b] - CORNER[a]) + (P[:, b] - P[:, a])

    def _members(self, q):
        """(w / 6, trio, K) of the members of condition q; K (24, 9) maps the corner
        displacements to the 3 edge vectors."""
        out = []
        for w, trio in self.table[0][q]:
            dm = np.zeros((8, 3))
            for e, g in enumerate(trio):
                a, b = self.table[1][g]
                dm[a, e], dm[b, e] = -1.0, 1.0
            out.append((w / 6.0, trio, np.kron(dm, np.eye(3))))
        return out

    def vols_grads(self, U, tv, kind, grads=True):
        """Values (m,) and gradients (m, 8, 3) w.r.t. the 8 slots (zero on an unused slot)."""
        m = len(kind)
        if COMPILED:
            va = np.empty(m)
            if not grads:
                return vols_into(self, U, tv, kind, va)
            gr = np.empty((m, 8, 3))
            _cgrads_threads(
                U, tv, kind, va, gr, self.off, self.koff0, self.T, numba.get_num_threads()
            )
            return va, gr
        v = np.zeros(m)
        g = np.zeros((m, 8, 3)) if grads else None
        for q in np.unique(kind):
            sel = np.flatnonzero(kind == q)
            P = U[tv[sel]]  # (m_q, 8, 3); an unused slot is never read as a vertex of the edges
            gq = np.zeros((sel.size, 8, 3)) if grads else None
            for c, trio, _K in self._members(q):
                e1, e2, e3 = (self._edge(P, i) for i in trio)
                c23 = np.cross(e2, e3)
                v[sel] += c * _dot3(e1, c23)
                if grads:
                    for i, ge in (
                        (trio[0], c23),
                        (trio[1], np.cross(e3, e1)),
                        (trio[2], np.cross(e1, e2)),
                    ):
                        a, b = self.table[1][i]
                        gq[:, b] += c * ge
                        gq[:, a] -= c * ge
            if grads:
                g[sel] = gq
        return (v, g) if grads else v

    def vols(self, U, tv, kind):
        return self.vols_grads(U, tv, kind, grads=False)

    def _member_hess(self, P, c, trio, K):
        """(n, 24, 24) Hessian of c * det(e1, e2, e3): linear in the edges, skew blocks."""
        z = np.zeros(len(P))

        def skew(a):
            return np.stack(
                [z, -a[:, 2], a[:, 1], a[:, 2], z, -a[:, 0], -a[:, 1], a[:, 0], z], 1
            ).reshape(-1, 3, 3)

        s1, s2, s3 = (skew(self._edge(P, g)) for g in trio)
        o = np.zeros_like(s1)
        E = np.block([[o, -c * s3, c * s2], [c * s3, o, -c * s1], [-c * s2, c * s1, o]])
        return K @ E @ K.T

    def vols_hess(self, U, tv, kind):
        """(m, 24, 24) Hessians of the values; index = slot * 3 + component."""
        H = np.zeros((len(kind), 24, 24))
        for q in np.unique(kind):
            sel = np.flatnonzero(kind == q)
            P = U[tv[sel]]
            for c, trio, K in self._members(q):
                H[sel] += self._member_hess(P, c, trio, K)
        return H

    def psd_hess(self, U, tv, kind, w1):
        """(m, 24, 24): per simplex, the sum over its members of the positive semi-definite
        part of w1 * (the member's Hessian). The plain reference: eigh of each member."""
        w1 = np.asarray(w1, dtype=np.float64)
        out = np.zeros((len(kind), 24, 24))
        for q in np.unique(kind):
            sel = np.flatnonzero(kind == q)
            P = U[tv[sel]]
            for c, trio, K in self._members(q):
                lam, Q = np.linalg.eigh(w1[sel][:, None, None] * self._member_hess(P, c, trio, K))
                out[sel] += (Q * np.maximum(lam, 0.0)[:, None, :]) @ Q.transpose(0, 2, 1)
        return out


def bar(s, sh):
    return -((s - sh) ** 2) * np.log(s / sh)


def bar1(s, sh):
    return -2.0 * (s - sh) * np.log(s / sh) - (s - sh) ** 2 / s


def bar2(s, sh):
    return -2.0 * np.log(s / sh) - 4.0 * (s - sh) / s + ((s - sh) / s) ** 2


def barsum(s, sh, kap, label, ncomp):
    """Per-region barrier energy of the tets with slack below sh. A trial point with a
    non-positive slack is rejected by the step rule, so those tets are left out here."""
    m = (s < sh) & (s > 0)
    return np.bincount(label[m], weights=kap * bar(s[m], sh), minlength=ncomp)


SIZES = (129, 65, 33, 17, 9, 5, 3)  # box widths of the smoothed targets, coarsest first
HESS_CHUNK = 250_000  # simplices per chunk in the curvature assembly


def smooth(phi, size):
    """Three passes of a box filter of width `size` per component (close to a Gaussian of
    sigma size / 2; cost independent of size), edges replicated. On an axis shorter than
    `size` the box is the largest odd width that fits."""
    from scipy.ndimage import uniform_filter

    sz = [min(size, n if n % 2 else n - 1) for n in phi.shape[1:]]
    out = np.empty(phi.shape, dtype=np.float64)
    for c in range(phi.shape[0]):
        a = np.asarray(phi[c], dtype=np.float64)
        for _ in range(3):
            a = uniform_filter(a, size=sz, mode='nearest')
        out[c] = a
    return out


def curvature(mesh, u, tv, kind, w1, cm, fi, size, chunk=None):
    """Sum over simplices t of the PSD part of w1[t] * Hess V_t on the components fi, scattered
    to rows cm[t, p] and columns cm[t, q]; (size, size) CSR. Assembled `chunk` simplices at a
    time (default HESS_CHUNK) so the per-simplex Hessians never exist for all of them at once."""
    chunk = chunk or HESS_CHUNK
    P = None
    for a in range(0, tv.shape[0], chunk):
        sl = slice(a, a + chunk)
        if isinstance(mesh, MeshCell):  # the member-wise positive part, no whole-Hessian eigh
            Eh = mesh.psd_hess(u, tv[sl], kind[sl], w1[sl])[:, fi[:, None], fi[None, :]]
        else:
            Eh = (
                w1[sl][:, None, None]
                * mesh.vols_hess(u, tv[sl], kind[sl])[:, fi[:, None], fi[None, :]]
            )
            w, Q = np.linalg.eigh(Eh)
            Eh = (Q * np.maximum(w, 0.0)[:, None, :]) @ Q.transpose(0, 2, 1)
        cmc = cm[sl]
        Pc = sp.coo_matrix(
            (
                Eh.ravel(),
                (
                    np.broadcast_to(cmc[:, :, None], Eh.shape).ravel(),
                    np.broadcast_to(cmc[:, None, :], Eh.shape).ravel(),
                ),
            ),
            shape=(size, size),
        ).tocsr()
        P = Pc if P is None else P + Pc
    return P


def assemble_slots(mesh, u, tv, kind, gr, w1, d2, F, rF):
    """The Newton matrix I + J^T diag(d2) J + P and the gradient r + J^T w1 on the free
    vertices F (ascending ids) of the system, assembled in compiled code straight into block
    slots; equal to the sparse path of fsp_local to rounding (another order of summation).

    Returns (Hd, cols, g): Hd[r, s] is the 3 x 3 block of row vertex r and column vertex
    cols[r, s] (local ids in F; -1: no simplex couples the pair), slot s = the id offset
    mesh.slot_off[s], so a row's used slots are in ascending column order; g has 3 entries
    per vertex of F. tv, kind, gr, w1, d2: the active simplices, the gradients of their
    volumes (m, 4, 3) and the two barrier weights; rF = (u - u_in)[F]. P is the positive
    semi-definite part of w1 * Hess V per simplex (_psd_curv), HESS_CHUNK simplices at a time.
    For a MeshCell the gradients are (m, 8, 3), a row has 27 slots, and the curvature term and
    the scatter are one compiled pass, not _psd_curv by HESS_CHUNK: _cassemble_bands, one band
    of y layers a thread (each thread makes all the sums into its own rows), with the same bits
    whatever the thread count or the bounds of the bands."""
    lf = np.full(mesh.n, -1, dtype=np.int64)
    lf[F] = np.arange(F.size)
    ns = mesh.slot_off.size
    Hd = np.zeros((F.size, ns, 3, 3))
    cols = np.full((F.size, ns), -1, dtype=np.int64)
    cols[:, ns // 2] = np.arange(F.size)  # the identity: the diagonal block is slot ns // 2
    Hd[:, ns // 2, 0, 0] = Hd[:, ns // 2, 1, 1] = Hd[:, ns // 2, 2, 2] = 1.0
    g = rF.ravel().copy()
    if isinstance(mesh, MeshCell):  # curvature and scatter in one pass, a band of layers a thread
        _, H, W = mesh.shape
        # the count is read here: numba caches no kernel that reads it
        # ponytail: bands along y only; the longest axis if fields with few y layers ever matter
        lo = _band_bounds(tv, kind, mesh.koff0, H, W, numba.get_num_threads())
        _cassemble_bands(
            u,
            tv,
            kind,
            lf,
            gr,
            d2,
            w1,
            mesh.slot,
            Hd,
            cols,
            g,
            mesh.off,
            mesh.koff0,
            mesh.T,
            lo,
            H,
            W,
        )
        return Hd, cols, g
    for t0 in range(0, tv.shape[0], HESS_CHUNK):
        sl = slice(t0, t0 + HESS_CHUNK)
        Eh = np.empty((tv[sl].shape[0], 12, 12))
        _psd_curv(u, tv[sl], kind[sl], w1[sl], Eh, EDGE0, SIGN, TQ)
        _scatter(tv, kind, lf, Eh, gr, d2, w1, mesh.slot, Hd, cols, g, t0)
    return Hd, cols, g


MG_MIN = 150_000  # unknowns from which a large part goes to the multigrid (mg_min=None)
MG_COARSEST = 300  # block rows at which the box hierarchy ends in a dense factor
# ponytail: complete_near_wall solves one dense system of at most NEAR_ROWS simplices, the
# smallest slacks first; a sparse factorisation of Z H Z^T if a block ever has more of them
NEAR_ROWS = 500


def _mg_build(indptr, indices, data, z, y, x):
    """The levels of the box hierarchy for a matrix in 3 x 3 blocks (rows sorted) whose block
    rows are grid vertices (z, y, x), ascending in (z, y, x); z, y, x are int64 arrays (a box key
    packs three 21-bit coordinates). A level groups its rows into the
    2 x 2 x 2 boxes of its grid; the interpolation is constant on a box and the next matrix
    is the sum of the blocks of each pair of boxes (27 fixed slots a box). Per level: its
    matrix, the inverses of its diagonal blocks, the box of each row. The last level (at most
    MG_COARSEST rows, or no two rows in one box) holds a dense Cholesky factor instead.
    Raises numpy.linalg.LinAlgError when a level cannot be set up."""
    levels = []
    while True:
        nb = indptr.size - 1
        cz, cy, cx = z >> 1, y >> 1, x >> 1
        ukey, agg = np.unique((cz << 42) | (cy << 21) | cx, return_inverse=True)
        nc = ukey.size
        if nb <= MG_COARSEST or nc == nb:
            if nb > 4 * MG_COARSEST:  # a dense factor of this size is no coarse solve
                raise np.linalg.LinAlgError(f'{nb} block rows are left and no two share a box')
            dense = sp.bsr_matrix((data, indices, indptr), shape=(3 * nb, 3 * nb)).toarray()
            chol = sla.cho_factor(dense, check_finite=False)
            levels.append(dict(indptr=indptr, indices=indices, data=data, agg=None, chol=chol))
            return levels
        z, y, x = ukey >> 42, (ukey >> 21) & 0x1FFFFF, ukey & 0x1FFFFF
        Hc = np.zeros((nc, 27, 3, 3))
        colsc = np.full((nc, 27), -1, dtype=np.int64)
        _coarsen(indptr, indices, data, agg, z, y, x, Hc, colsc)
        rows = np.repeat(np.arange(nb), np.diff(indptr))
        dinv = np.ascontiguousarray(np.linalg.inv(data[indices == rows]))
        levels.append(dict(indptr=indptr, indices=indices, data=data, dinv=dinv, agg=agg, nc=nc))
        rr, ss = np.nonzero(colsc >= 0)  # row by row, slots ascending: columns ascending
        indptr = np.concatenate(([0], np.cumsum(np.bincount(rr, minlength=nc))))
        indices, data = colsc[rr, ss], np.ascontiguousarray(Hc[rr, ss])


def _mg_cycle(levels, li, b):
    """One V cycle for A x = b from x = 0 on level li: a forward block Gauss-Seidel sweep, the
    correction from the next level, a backward sweep. Symmetric and positive, so CG may use
    it as its preconditioner."""
    lv = levels[li]
    if lv['agg'] is None:
        return sla.cho_solve(lv['chol'], b, check_finite=False)
    x = np.zeros_like(b)
    _gs_sweep(lv['indptr'], lv['indices'], lv['data'], lv['dinv'], b, x, True)
    r = np.empty_like(b)
    _bsr3_matvec(lv['indptr'], lv['indices'], lv['data'], x, r)
    np.subtract(b, r, out=r)
    rc = np.zeros(3 * lv['nc'])
    _restrict(lv['agg'], r, rc)
    _prolong_add(lv['agg'], _mg_cycle(levels, li + 1, rc), x)
    _gs_sweep(lv['indptr'], lv['indices'], lv['data'], lv['dinv'], b, x, False)
    return x


def _mg_pcg(levels, b, iters):
    """CG preconditioned by one V cycle (_mg_cycle), from x = 0, `iters` iterations: there is
    no test on the residual. It ends earlier only for b = 0 or on a breakdown: when the
    curvature along a direction, or the product of the residual with its preconditioned self,
    is not positive (also an underflow to zero, or nan): what is there is kept. Returns
    (x, iterations done)."""
    lv = levels[0]
    x, r, q = np.zeros_like(b), b.copy(), np.empty_like(b)
    if not b.any():
        return x, 0
    p, rho_prev = None, 1.0
    for it in range(iters):
        zv = _mg_cycle(levels, 0, r)
        rho = float(r @ zv)
        p = zv if it == 0 else zv + (rho / rho_prev) * p
        _bsr3_matvec(lv['indptr'], lv['indices'], lv['data'], p, q)
        pq = float(p @ q)
        if not (pq > 0.0 and rho > 0.0):
            return x, it
        alpha = rho / pq
        x += alpha * p
        r -= alpha * q
        rho_prev = rho
    return x, iters


def solve_slots(Hd, cols, rhs, small, cg_max, rtol, stat, mg=0, mg_min=0, coords=None):
    """solve_blocks for the matrix of assemble_slots. The connected regions are found on the
    vertex graph; the vertices of regions with at most `small` unknowns go to one sparse
    direct factorisation, the others to the compiled Jacobi-PCG loop (_pcg). Either set's rows
    are packed into block storage first (the used slots in slot order: sorted), so the product
    inside it is _bsr3_matvec. With `mg` above 0, a large part of at least `mg_min` unknowns
    is solved by `mg` iterations of CG preconditioned by a V cycle of the box multigrid
    (_mg_pcg) in place of _pcg; `coords` is (the grid vertex id of each row of Hd, the grid's
    shape); a set-up that fails is reported on stderr and that solve takes _pcg; multigrid
    iterations are counted in stat['mg'], not in stat['cg']. Returns (x, vertices in small
    regions, vertices in large regions)."""
    nF, ns = cols.shape
    x = np.zeros_like(rhs)
    r, s = np.nonzero(cols >= 0)
    adj = sp.csr_matrix((np.ones(r.size, dtype=np.int8), (r, cols[r, s])), shape=(nF, nF))
    _, lab = connected_components(adj, directed=False)
    del r, s, adj
    is_small = 3 * np.bincount(lab)[lab] <= small  # `small` counts unknowns, not vertices
    for small_part in (True, False):
        rv = np.flatnonzero(is_small == small_part)
        if rv.size == 0:
            continue
        to = np.full(nF, -1, dtype=np.int64)
        to[rv] = np.arange(rv.size)
        c = cols[rv]
        rr, ss = np.nonzero(c >= 0)  # row by row, slots ascending
        indptr = np.concatenate(([0], np.cumsum(np.bincount(rr, minlength=rv.size))))
        indices, data = to[c[rr, ss]], Hd[rv[rr], ss]
        idx = (3 * rv[:, None] + np.arange(3)).ravel()  # the unknowns of these vertices
        if small_part:
            B = sp.bsr_matrix((data, indices, indptr), shape=(idx.size, idx.size))
            x[idx] = spla.splu(B.tocsc()).solve(rhs[idx])
            continue
        dinv = 1.0 / Hd[rv, ns // 2][:, (0, 1, 2), (0, 1, 2)].ravel()
        if mg and idx.size >= mg_min:
            vid, shape = coords
            zc, rem = np.divmod(vid[rv], shape[1] * shape[2])
            yc, xc = np.divmod(rem, shape[2])
            try:
                levels = _mg_build(indptr, indices, data, zc, yc, xc)
            except np.linalg.LinAlgError as err:  # a level did not factor
                print(
                    f'   multigrid set-up failed ({err}): the diagonal CG for this solve',
                    file=sys.stderr,
                    flush=True,
                )
            else:
                x[idx], its = _mg_pcg(levels, rhs[idx], mg)
                stat['mg'] += its
                continue
        x[idx], its = _pcg(indptr, indices, data, dinv, rhs[idx], rtol, cg_max)
        stat['cg'] += its
    n_small = int(is_small.sum())
    return x, n_small, nF - n_small


def inflate(mesh, u, u_in, vol, s_lim, max_pass=12, min_step=1e-3):
    """Phase 0. Monotone per-vertex inflation toward the input, until a pass moves no
    vertex by more than min_step px (it is only a starting point for phase 1).
    No tet may end below slack s_lim (or below its current slack, if that is lower).

    One pass: every vertex with distance left tries its full remaining step; a tet that
    objects halves the step of its four vertices (for a MeshCell, of its corners, 4 to 8); repeat until no tet objects. Only the
    tets next to a vertex whose step changed are re-evaluated.
    """
    if vol is None and not (COMPILED and mesh.dim == 3):
        raise ValueError('vol=None needs the compiled 3D path')
    for p in range(max_pass):
        d = u_in - u
        in_a = np.abs(d).max(1) > 1e-13
        A = np.flatnonzero(in_a)
        if A.size == 0:
            return p
        alpha = in_a.astype(np.float64)
        ut = u + d  # full step everywhere (d is zero off A)
        if vol is None:  # nothing kept per simplex: the values at u are computed when needed
            if isinstance(mesh, MeshCell):  # the scan on numba's threads, the count read here
                nth = numba.get_num_threads()
                _cinflate_loop_threads(
                    u, d, alpha, ut, A, s_lim, TAU, *mesh.shape, mesh.off, mesh.T, nth
                )
            else:
                _inflate_lazy(
                    u, d, alpha, ut, A, s_lim, TAU, *mesh.shape, mesh.tet_off, EDGE0, SIGN
                )
            step = alpha[A, None] * d[A]
            u[A] += step
            full = A[alpha[A] == 1.0]
            u[full] = u_in[full]  # a full step lands exactly on the input
            if np.abs(step).max() < min_step:
                return p + 1
            continue
        v_try = vol.copy()
        # the cell element has no compiled loop with values: it takes the generic one below
        if COMPILED and mesh.dim == 3 and not isinstance(mesh, MeshCell):
            # the same sets, found with marks (_inflate_loop)
            _inflate_loop(
                u, d, alpha, ut, vol, v_try, A, s_lim, TAU, *mesh.shape, mesh.tet_off, EDGE0, SIGN
            )
        else:
            ch = A
            while (
                True
            ):  # ends: steps only shrink, and all-zero steps reproduce the current feasible state
                bad = []
                for ids in mesh.chunks(ch):  # only the tets next to a vertex whose step changed
                    vols_ids_into(mesh, ut, ids, v_try)
                    bad.append(ids[v_try[ids] - TAU < np.minimum(vol[ids] - TAU, s_lim)])
                ob = np.unique(mesh.simplices(np.concatenate(bad))[0])
                ch = ob[alpha[ob] > 0]  # fixed or already frozen vertices have nothing to give
                if (
                    ch.size == 0
                ):  # only round-off objections left: those tets sit at their current state
                    break
                alpha[ch] *= 0.5
                alpha[ch[alpha[ch] < 1e-9]] = 0.0
                ut[ch] = u[ch] + alpha[ch, None] * d[ch]
        step = alpha[A, None] * d[A]
        u[A] += step
        full = A[alpha[A] == 1.0]
        u[full] = u_in[full]  # a full step lands exactly on the input
        vol[:] = v_try  # equal to vol on every tet that was not re-evaluated
        if np.abs(step).max() < min_step:
            return p + 1
    return max_pass


def solve_blocks(H, rhs, small, cg_max, rtol, stat, k=3):
    """Solve the SPD block system H x = rhs. H is block-diagonal by connected region:
    the small blocks go to one sparse direct factorisation (no fill across blocks), the
    large ones to Jacobi-PCG."""
    x = np.zeros_like(rhs)
    _, lab = connected_components(H, directed=False)
    is_small = np.bincount(lab)[lab] <= small  # `small` counts unknowns, not vertices
    idx = np.flatnonzero(is_small)
    if idx.size:
        x[idx] = spla.splu(H[idx][:, idx].tocsc()).solve(rhs[idx])
    idx = np.flatnonzero(~is_small)
    if idx.size:
        Hb = H[idx][:, idx].tocsr()
        cnt = [0]

        def cb(_xk, cnt=cnt):
            cnt[0] += 1

        x[idx], _ = spla.cg(
            Hb, rhs[idx], rtol=rtol, maxiter=cg_max, M=sp.diags(1.0 / Hb.diagonal()), callback=cb
        )
        stat['cg'] += cnt[0]
    return x, int(is_small.sum()) // k, int((~is_small).sum()) // k


def regions(n, A, tv_m, whole=None):
    """Connected components of the moving vertices A (sorted vertex ids) through the simplices
    tv_m ((m, nv) vertex ids). `whole` = (mesh, tid), given by a caller that promises tv_m is
    every condition of whole cells, in the order of mesh.touching (tid are their ids): on the
    compiled path with a mesh whose table has a kind using all 8 corners the labels are then
    read from the cells (_uf_cells), the same labels as from the conditions.
    Returns (ncomp, vlab, tlab): the number of components, the label of each vertex of A, and
    the label of each simplex. Each simplex links its moving vertices to the largest of them
    (nv - 1 links instead of all pairs); SciPy numbers components in the order of their lowest
    vertex, so the labels equal those of the all-pairs graph, not only the partition. A simplex
    with no vertex of A gets the label of the last vertex of A, as before. On the compiled 3D
    path the components come from a union-find over the simplices (_uf_labels), numbered as
    SciPy numbers them (by the lowest vertex of each)."""
    assert A.size < 2**31
    la = np.full(n, -1, dtype=np.int32)
    la[A] = np.arange(A.size, dtype=np.int32)
    if COMPILED and tv_m.shape[1] == 8:  # the cell element: no table of local ids
        vlab = np.empty(A.size, dtype=np.int32)
        tlab = np.empty(tv_m.shape[0], dtype=np.int32)
        if whole is not None and whole[0].full:
            mesh, tid = whole
            cells = np.ascontiguousarray(tid[:: mesh.nq] // mesh.nq)
            ncomp = _uf_cells(
                cells, mesh.shape[1], mesh.shape[2], mesh.off, mesh.kind_corner, la, A.size,
                vlab, tlab,
            )  # fmt: skip
            return ncomp, vlab, tlab
        return _uf_tv(tv_m, la, A.size, vlab, tlab), vlab, tlab
    tl = la[tv_m]  # (m, nv) local ids, -1 = a vertex that does not move
    rep = tl.max(1)
    if COMPILED:
        vlab = np.empty(A.size, dtype=np.int32)
        ncomp = _uf_labels(tl, rep, A.size, vlab)
        return ncomp, vlab, vlab[rep]
    ei, ej = [], []
    for i in range(tl.shape[1]):
        ok = (tl[:, i] >= 0) & (tl[:, i] != rep)  # rep >= 0 whenever tl[:, i] >= 0
        ei.append(tl[ok, i])
        ej.append(rep[ok])
    ei, ej = np.concatenate(ei), np.concatenate(ej)
    adj = sp.coo_matrix((np.ones(ei.size, dtype=np.int8), (ei, ej)), shape=(A.size, A.size))
    ncomp, vlab = connected_components(adj, directed=False)
    return ncomp, vlab, vlab[rep]


def low_slack(vol, s_hat, chunk=50_000_000):
    """Ids of the simplices whose slack vol - TAU is below s_hat: the same ids, in the same
    order, as np.flatnonzero(vol - TAU < s_hat), found `chunk` simplices at a time."""
    parts = [
        a + np.flatnonzero(vol[a : a + chunk] - TAU < s_hat) for a in range(0, vol.size, chunk)
    ]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.intp)


def low_after(low, tid, v_new, s_hat):
    """low_slack(vol, s_hat) after vol[tid] = v_new, from the set before: `low` and `tid`
    are sorted ids without repeats; the ids of tid leave the set and those with
    v_new - TAU < s_hat come back. No scan of vol."""
    if tid.size == 0:
        return low
    pos = np.searchsorted(low, tid)
    at = np.minimum(pos, max(low.size - 1, 0))
    hit = (pos < low.size) & (low[at] == tid) if low.size else np.zeros(tid.size, dtype=bool)
    kept = np.delete(low, pos[hit])
    back = tid[v_new - TAU < s_hat].astype(low.dtype, copy=False)
    return np.insert(kept, np.searchsorted(kept, back), back)


def vols_into(mesh, U, tv, kind, out, rows=None, chunk=3_000_000):
    """out[rows] = mesh.vols(U, tv[rows], kind[rows]), `chunk` simplices at a time
    (rows=None: every row). Returns out. On a 3D mesh with numba installed (COMPILED) the compiled
    kernel does all rows in one call and `chunk` is not used: the same bits as the NumPy path."""
    assert rows is None or rows.dtype.kind in 'iu', 'rows must be an index array'
    if COMPILED and isinstance(mesh, MeshCell):
        rows = np.arange(tv.shape[0]) if rows is None else rows
        nth = numba.get_num_threads()
        _cvals_rows_threads(U, tv, kind, rows, out, mesh.off, mesh.koff0, mesh.T, nth)
        return out
    if COMPILED and mesh.dim == 3:
        rows = np.arange(tv.shape[0]) if rows is None else rows
        _vols3_rows(U, tv, kind, rows, out, EDGE0, SIGN)
        return out
    for a in range(0, tv.shape[0] if rows is None else rows.size, chunk):
        if rows is None:
            out[a : a + chunk] = mesh.vols(U, tv[a : a + chunk], kind[a : a + chunk])
        else:
            r = rows[a : a + chunk]
            out[r] = mesh.vols(U, tv[r], kind[r])
    return out


def vols_ids_into(mesh, U, ids, out):
    """out[ids] = the volumes of the simplices with these ids. Returns out."""
    if COMPILED and isinstance(mesh, MeshCell):
        nth = numba.get_num_threads()
        _cvals_ids_threads(
            U, ids, out, mesh.shape[1], mesh.shape[2], mesh.nq, mesh.off, mesh.T, nth
        )
    elif COMPILED and mesh.dim == 3:
        _vols3_ids(U, ids, out, mesh.shape[1], mesh.shape[2], mesh.tet_off, EDGE0, SIGN)
    else:
        tv, kind = mesh.simplices(ids)
        out[ids] = mesh.vols(U, tv, kind)
    return out


def min_vol(mesh, U):
    """The smallest volume over all simplices of the mesh under U ((n, dim), C-contiguous),
    as a float, with no array per simplex (chunks of 3,000,000 ids off the compiled 3D path)."""
    if COMPILED and isinstance(mesh, MeshCell):
        return float(_cmin_vol(U, *mesh.shape, mesh.off, mesh.T))
    if COMPILED and mesh.dim == 3:
        return float(_min_vol(U, *mesh.shape, mesh.tet_off, EDGE0, SIGN))
    buf, best = np.empty(mesh.n_simp), np.inf
    for a0 in range(0, mesh.n_simp, 3_000_000):
        ids = np.arange(a0, min(mesh.n_simp, a0 + 3_000_000))
        best = min(best, float(vols_ids_into(mesh, U, ids, buf)[ids].min()))
    return best


def complete_near_wall(Hd, cols, b, x, F, tv, gr, sa, near):
    """The solution x of a Newton system (the Hd, cols of assemble_slots; right-hand side b),
    completed on the simplices near the wall. With Z the volume gradients gr, on the unknown
    vertices F, of the simplices whose slack sa is below `near` (tv: their vertices), returns
    x + Z^T y with (Z H Z^T) y = Z (b - H x): the minimiser of the Newton model
    x.Hx / 2 - b.x over x + span(Z^T), a Galerkin correction. An iterative solve leaves an
    error on these rows that is small against x and large against their slack (see the module
    docstring); the model's value can only fall, so x stays a descent direction. At most
    NEAR_ROWS simplices, the smallest slacks first. Returns x itself when none of them has an
    unknown vertex, and when LAPACK fails on the dense system (said on stderr)."""
    K = np.flatnonzero(sa < near)
    if K.size > NEAR_ROWS:
        K = np.sort(K[np.argsort(sa[K], kind='stable')[:NEAR_ROWS]])  # ties: the lower index
    lf = np.searchsorted(F, tv[K])
    lf[lf == F.size] = 0
    unk = F[lf] == tv[K]  # the vertices of these simplices that are unknowns
    keep = unk.any(1)
    K, lf, unk = K[keep], lf[keep], unk[keep]
    if K.size == 0:
        return x
    one = unk.ravel()
    rows, cc = np.repeat(np.arange(K.size), tv.shape[1])[one], lf.ravel()[one]
    Z = sp.csr_matrix(
        (
            gr[K].reshape(-1, 3)[one].ravel(),
            (np.repeat(rows, 3), (3 * cc[:, None] + np.arange(3)).ravel()),
        ),
        shape=(K.size, 3 * F.size),
    )
    R = np.unique(cc)  # the rows of H these simplices touch
    cR = cols[R]
    ri, si = np.nonzero(cR >= 0)  # row by row, slots ascending: columns ascending
    HR = sp.bsr_matrix(
        (
            Hd[R[ri], si],
            cR[ri, si],
            np.concatenate(([0], np.cumsum(np.bincount(ri, minlength=R.size)))),
        ),
        shape=(3 * R.size, 3 * F.size),
    ).tocsr()
    iR = (3 * R[:, None] + np.arange(3)).ravel()
    ZR = Z[:, iR]
    M = (ZR @ (HR @ Z.T)).toarray()
    rz = ZR @ (b[iR] - HR @ x)
    sc = 1.0 / np.sqrt(np.maximum(np.diag(M), 1e-300))  # the rows scaled to a unit diagonal
    try:
        y = sc * np.linalg.lstsq(M * sc[:, None] * sc[None, :], sc * rz, rcond=None)[0]
    except np.linalg.LinAlgError as err:  # LAPACK gave up (a matrix that is not finite)
        print(
            f'   near: the dense solve failed ({err}): the direction as the solve left it',
            file=sys.stderr,
            flush=True,
        )
        return x
    return x + Z.T @ y


def widen(mesh, u, u_in, vol, off, act, tv, kind, kap, s_hat, wide, settled, fixed):
    """The wide form (wide=theta, see the module docstring): the ids, ascending, of the
    simplices outside the barrier's range that the pull would crush at this Newton step, and
    the weights they take in the Newton matrix (_wide_scan). act, tv, kind: the active
    simplices (inside the range and in the system); off: the vertices off the input. The
    barrier's forces are taken at the volumes the solver holds (vol). Compiled 3D path only."""
    w1 = kap * bar1(vol[act] - TAU, s_hat)
    G = np.zeros((mesh.n, 3))  # touched only around the vertices that move
    cand = np.zeros(mesh.n, dtype=bool)
    _wide_grad(u, u_in, off, tv, kind, w1, settled, fixed, EDGE0, SIGN, G, cand)
    return _wide_scan(
        u, G, vol, cand, settled, fixed, wide, s_hat, TAU, *mesh.shape, mesh.tet_off, EDGE0, SIGN
    )


def _mg_of(mg, dim, inplane):
    """The multigrid iterations a run uses for its large linear solves: mg, or Mesh3.mg for
    None. The multigrid exists on the compiled 3D path with three unknowns a vertex only:
    elsewhere None gives 0 and a count above 0 is refused."""
    can = COMPILED and dim == 3 and not inplane
    if mg is None:
        return Mesh3.mg if can else 0
    if mg < 0:
        raise ValueError('mg must be 0 or more (iterations of the multigrid CG)')
    if mg and not can:
        raise ValueError(
            'mg needs the compiled 3D path with three unknowns a vertex: no 2D field, no inplane, no FSP_COMPILED=0'
        )
    return mg


def _wide_of(wide, dim, inplane):
    """The theta a run uses for the wide form of the Newton system (see the module docstring):
    wide, or Mesh3.wide for None. The wide form exists on the compiled 3D path with three
    unknowns a vertex only: elsewhere None gives 0 and a theta above 0 is refused."""
    can = COMPILED and dim == 3 and not inplane
    if wide is None:
        return Mesh3.wide if can else 0.0
    if wide < 0:
        raise ValueError('wide must be 0 or more (theta of the wide form)')
    if wide and not can:
        raise ValueError(
            'wide needs the compiled 3D path with three unknowns a vertex: no 2D field, no inplane, no FSP_COMPILED=0'
        )
    return float(wide)


def _near_of(near, dim, inplane):
    """The slack below which a run completes its linear solves (complete_near_wall; see the
    module docstring): near, or Mesh3.near for None. It exists on the compiled 3D path with
    three unknowns a vertex only, as the multigrid whose error it removes: elsewhere None gives
    0 and a value above 0 is refused."""
    can = COMPILED and dim == 3 and not inplane
    if near is None:
        return Mesh3.near if can else 0.0
    if not near >= 0:  # a nan too
        raise ValueError('near must be 0 or more (the slack below which a solve is completed)')
    if near and not can:
        raise ValueError(
            'near needs the compiled 3D path with three unknowns a vertex: no 2D field, no inplane, no FSP_COMPILED=0'
        )
    return float(near)


def _conditions_of(conditions, ndim, inplane, wide):
    """True for conditions='all' (the 35 conditions a cell, MeshCell), False for 'six' (the
    six tetrahedra, Mesh3 / Mesh2). wide is the caller's argument as given: None is not a
    refusal. Raises ValueError for another value, and for what 'all' is not built for."""
    if conditions not in ('six', 'all'):
        raise ValueError(f"conditions must be 'six' or 'all', not {conditions!r}")
    if conditions == 'six':
        return False
    if ndim != 4:
        raise ValueError("conditions='all' is for 3D fields (2D has no such gap)")
    if inplane:
        raise ValueError("conditions='all' is not built for inplane=True")
    if wide is not None and not wide <= 0:  # a nan too
        raise ValueError("conditions='all' is not built for the wide form (wide > 0)")
    return True


def _threads_of(threads):
    """The numba threads a solve runs on: threads, or os.cpu_count() for None, on the compiled
    path at most numba's maximum (numba.config.NUMBA_NUM_THREADS). A count below 1 is refused.
    The count changes the time only, never a result."""
    if threads is None:
        threads = os.cpu_count() or 1
    if threads < 1:
        raise ValueError('threads must be 1 or more')
    if COMPILED:
        threads = min(threads, numba.config.NUMBA_NUM_THREADS)
    return threads


def fsp_local(
    phi, mus=(0.05, 0.01, 0.002, 0.0004), s_hat=None, max_newton=60, tol=None, cg_max=200, rtol=1e-4, small=1500,
    inplane=False, budget=None, snap_every=0, on_level=None, log=print, start='identity',
    init=None, fixed=None, refine=None, hold=None, mg=None, mg_min=None, wide=None,
    near=None, conditions='six', threads=None,
):  # fmt: skip
    """Returns the corrected field, (3, D, H, W) or (2, H, W). Every accepted iterate has all
    simplex volumes > TAU. s_hat=None takes the mesh's own (0.05 in 3D, 0.15 in 2D);
    tol=None takes the mesh's own (1e-3 in 3D, 1e-5 in 2D); refine=None takes the mesh's own
    (2 in 3D, 0 in 2D); hold=None takes the mesh's own (0.1 in 3D, 0 in 2D).

    inplane: (3D only) move dy and dx only (the input must have dz == 0, and the output keeps it).
    budget: seconds; the Newton phase stops there and the current, certified field is returned.
    on_level's statistics carry complete: True when the reported level ran to its own end (its
    regions retired or max_newton steps), False when the budget cut it; a level for which no time
    was left is not run and not reported. They also carry exit, held and smin of the level (how
    its Newton loop ended, see the module docstring); the report of the start has none of them.
    start: 'identity' (inflate from the identity) or 'multiscale' (from the mean shift, through
    smoothed targets of widths SIZES, then the input).
    snap_every: also report (on_level) every this many Newton steps.
    init: a field of the shape of phi to start the Newton phase from, in place of the start (no
    inflation is run). It must already be certified: every simplex above TAU.
    fixed: boolean array with one entry per vertex (the grid shape, or flat in C order). These
    vertices never move: no data step, not unknowns of the Newton system, and a simplex made only
    of fixed or settled vertices is left out of the system. Needs init (the start moves everything).
    refine: after the halving, this many further trials that refine the length of a cut step
    upward (a + a/2, then +- a/4, ...), each under the same tests; 0 keeps the halved length.
    The halving starts at the first length that no simplex clearly refuses (_refused_lengths;
    compiled 3D path), which changes no result.
    hold: a region that is not retired and whose step gained at most hold * tol * (1 + its merit),
    or that could not step at all, is held (as fixed vertices are) for the rest of the level; 0
    switches it off. The holds of a level end with it; the caller's fixed array is not changed.
    mg: iterations of the multigrid-preconditioned CG that solves a large part of at least mg_min
    unknowns, in place of the diagonal CG (see the module docstring); None takes Mesh3.mg (12)
    where the multigrid exists (a 3D field, inplane off, the compiled path) and 0 elsewhere; 0
    switches it off; a count above 0 is refused where it does not exist. mg_min=None takes MG_MIN.
    wide: theta of the wide form of the Newton system (see the module docstring): at every
    Newton step the simplices outside the barrier's range that the pull would compress by more
    than theta times their slack join the system, with a weight and no barrier force. None
    takes Mesh3.wide (0: off) where the wide form exists (the compiled 3D path with three
    unknowns a vertex, as mg) and 0 elsewhere; a theta above 0 is refused where it does not
    exist.
    near: after the linear solve of a Newton step the direction is completed on the active
    simplices whose slack is below near (complete_near_wall; see the module docstring): the
    exact minimiser of the Newton model over their volume gradients. None takes Mesh3.near
    (1e-6) where it exists (the compiled 3D path with three unknowns a vertex, as mg) and 0
    elsewhere; 0 switches it off; a value above 0 is refused where it does not exist.
    conditions: 'six' (the default: the six Kuhn tetrahedra of a cell, today's test) or 'all'
    (a 3D field only): the 35 conditions of a cell (MeshCell), each a weighted sum of
    determinants of three cell edges divided by 6 (1/6 on an undeformed cell), all held above
    the one wall TAU: the 27 Bernstein coefficients of the Jacobian of the trilinear cell map,
    the six, and the central pair of tetrahedra. An output then passes the six, the ten (the
    8 corner coefficients and the central pair), the usual check (the central-difference
    Jacobian at a voxel is the mean of the 8 corner determinants of the cells around it) and
    the whole-cell test (the Jacobian anywhere in a cell is a mean of the 27 coefficients with
    non-negative weights). 'all' refuses, before any work:
    a 2D field (2D has no such gap between the tests); inplane=True and wide above 0 (not
    built for the cell element); fewer than 3 voxels along y or x (the 27 matrix slots of a
    vertex would coincide) and 2**31 voxels or more (MeshCell). With init=, the field must
    pass the 35. Everything else runs as under the six, with the same defaults; on the
    compiled path the start keeps no value per condition (the values are computed once after
    it when levels follow).
    threads: the numba threads of the compiled path (on them run, for the cell element, the
    assembly, the values, gradients, simplices and refused lengths, and the start); None takes
    os.cpu_count(), a count above numba's maximum takes that maximum, and a count below 1 is
    refused before any work. Set on entry and the caller's count restored on
    every exit; the NumPy path accepts and ignores it. It changes no result, bit for bit.
    """
    args = dict(locals())  # the arguments as given, for the body
    count = _threads_of(args.pop('threads'))
    if not COMPILED:  # the NumPy path: numba is not touched
        return _fsp_local(**args)
    before = numba.get_num_threads()
    numba.set_num_threads(count)
    try:
        return _fsp_local(**args)
    finally:
        numba.set_num_threads(before)


def _fsp_local(
    phi, mus, s_hat, max_newton, tol, cg_max, rtol, small, inplane, budget, snap_every, on_level,
    log, start, init, fixed, refine, hold, mg, mg_min, wide, near, conditions,
):  # fmt: skip
    """The work of fsp_local (see there), on the numba threads it set."""
    cells = _conditions_of(conditions, phi.ndim, inplane, wide)
    if cells:
        mesh = MeshCell(phi.shape[1:])
    else:
        mesh = (Mesh3 if phi.ndim == 4 else Mesh2)(phi.shape[1:])
    if s_hat is None:
        s_hat = mesh.s_hat
    if tol is None:
        tol = mesh.tol
    if refine is None:
        refine = mesh.refine
    if refine < 0:
        raise ValueError('refine must be 0 or more')
    if hold is None:
        hold = mesh.hold
    if hold < 0:
        raise ValueError('hold must be 0 or more')
    mg = _mg_of(mg, mesh.dim, inplane)
    if mg_min is None:
        mg_min = MG_MIN
    if mg_min < 0:
        raise ValueError('mg_min must be 0 or more')
    wide = _wide_of(wide, mesh.dim, inplane)
    if cells:
        # an explicit theta above 0 is refused by _conditions_of; a default of the tetrahedron
        # element (Mesh3.wide) must never reach the cell element, whose kinds the wide
        # kernels do not know
        wide = 0.0
    fast = COMPILED and mesh.dim == 3 and not inplane and not wide  # the compiled bookkeeping
    near = _near_of(near, mesh.dim, inplane)
    if cg_max is None or cg_max < 0:
        raise ValueError('cg_max must be 0 or more (the limit on CG iterations per solve)')
    if inplane and mesh.dim == 2:
        raise ValueError('inplane=True is only defined for 3D fields')
    n = mesh.n
    u_in = phi.reshape(mesh.dim, n).T.astype(np.float64).copy()
    u = np.zeros_like(u_in)
    comp = np.array([1, 2]) if inplane else np.arange(mesh.dim)  # free components
    k = comp.size
    if inplane and np.abs(u_in[:, 0]).max() > 0:
        raise ValueError('inplane=True needs an input with dz == 0')
    # the start alone on the compiled 3D path keeps no value per simplex (the six: the start
    # never ends a simplex under its slack limit, so a stored value never decides an objection);
    # the 35 conditions start without values whether or not levels follow (filled after it)
    lazy = COMPILED and mesh.dim == 3 and init is None and (cells or not len(mus))
    vol = None if lazy else np.full(mesh.n_simp, mesh.rest)  # the identity: at rest
    t0 = time.perf_counter()
    stat = dict(newton=0, cg=0, mg=0, trials=0, complete=True)

    if fixed is not None and init is None:
        raise ValueError('fixed= needs init= (the start moves every vertex)')
    has_fixed = fixed is not None and bool(np.any(fixed))
    fixed = np.zeros(n, dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool).ravel()
    if fixed.size != n:
        raise ValueError(f'fixed= has {fixed.size} entries for {n} vertices')
    if init is not None:  # start from a given certified field: no inflation
        if init.shape != phi.shape:
            raise ValueError(f'init= has shape {init.shape}, the field {phi.shape}')
        u[:] = init.reshape(mesh.dim, n).T
        for a0 in range(0, mesh.n_simp, 3_000_000):
            ids = np.arange(a0, min(mesh.n_simp, a0 + 3_000_000))
            vols_ids_into(mesh, u, ids, vol)
        if not vol.min() > TAU:
            if cells:
                raise ValueError(
                    f"init= is not certified under conditions='all': smallest condition {vol.min():+.5f}, wall {TAU}"
                )
            raise ValueError(
                f'init= is not certified: smallest simplex {vol.min():+.5f}, wall {TAU}'
            )
        passes = 0
    elif start == 'multiscale':
        u[:] = u_in.mean(0)  # a uniform shift: every simplex is still exactly at rest
        passes = 0
        for size in SIZES:
            passes += inflate(mesh, u, smooth(phi, size).reshape(mesh.dim, n).T, vol, 0.5 * s_hat)
        passes += inflate(mesh, u, u_in, vol, 0.5 * s_hat)
    elif start == 'identity':
        passes = inflate(mesh, u, u_in, vol, 0.5 * s_hat)
    else:
        raise ValueError(f'unknown start {start!r}')
    if vol is None and len(mus):  # the 35 conditions: the values once, after the start
        vol = np.empty(mesh.n_simp)
        for a0 in range(0, mesh.n_simp, 3_000_000):
            vols_ids_into(mesh, u, np.arange(a0, min(mesh.n_simp, a0 + 3_000_000)), vol)
    ut = u.copy()  # trial displacement; equal to u between Newton steps
    held = int((np.abs(u - u_in).max(1) > 0).sum())
    if log:
        vmin = min_vol(mesh, u) if vol is None else vol.min()
        log(
            f'   phase 0: {passes} passes, {time.perf_counter() - t0:.1f}s, held back {held} of {n} vertices, L2={np.linalg.norm(u - u_in):.3f} min={vmin:+.5f}'
        )
    if on_level:
        on_level('inflate', u.T.reshape(phi.shape).copy(), time.perf_counter() - t0, dict(stat))

    # Kept between steps, each updated where its inputs change (the accept): the vertices off the
    # input, the simplices under s_hat, the index map of the system (reset on the previous
    # system's vertices only) and a flag array for the system's vertices.
    if len(mus):  # the start alone (mus=()) builds none of it
        off_in = (u != u_in).any(1)
        low = low_slack(vol, s_hat)
        loc = np.full(n, -1, dtype=np.int64)
        loc_S = np.empty(0, dtype=np.int64)
        vflag = np.zeros(n, dtype=bool)
    fixed0, has_fixed0 = fixed, has_fixed  # what the caller fixed; a level adds its holds to a copy
    out_of_time = False
    for mu in mus:
        if (
            budget and time.perf_counter() - t0 > budget
        ):  # no time left: this level is not run, nor reported
            if log:
                log(
                    f'   budget of {budget:.0f}s reached before mu={mu:.0e}: returning the current certified field'
                )
            break
        kap = mu / s_hat**2
        if hold:
            fixed, has_fixed = fixed0.copy(), has_fixed0  # the holds of a level end with it
        settled = np.zeros(n, dtype=bool)  # vertices of regions that converged at this level
        why, n0 = 'cap', stat['newton']  # how the Newton loop of this level ends
        for it in range(max_newton):
            if budget and time.perf_counter() - t0 > budget:
                out_of_time = True
                stat['complete'] = False
                why = 'budget'
                break
            if snap_every and it and it % snap_every == 0 and on_level:
                on_level(
                    f'{mu}@{it}',
                    u.T.reshape(phi.shape).copy(),
                    time.perf_counter() - t0,
                    dict(stat),
                )
            act = low  # tets that feel the barrier (never changed in place below)
            if act.size:
                tv, kind = mesh.simplices(act)
                live = ~(settled | fixed)[tv].all(1) if has_fixed else ~settled[tv].all(1)
                act, tv, kind = act[live], tv[live], kind[live]
            off = off_in.copy()
            n_in = act.size  # the simplices inside the barrier's range; the wide form adds others
            if wide:
                if not n_in:
                    tv, kind = np.empty((0, 4), dtype=np.int64), np.empty(0, dtype=np.int64)
                ex, w_ex = widen(
                    mesh, u, u_in, vol, off, act, tv, kind, kap, s_hat, wide, settled, fixed
                )
                if ex.size:
                    tve, ke = mesh.simplices(ex)
                    act = np.concatenate([act, ex])
                    tv, kind = np.concatenate([tv, tve]), np.concatenate([kind, ke])
            if act.size:  # coupled by barrier
                vflag[tv] = True
                S = np.flatnonzero(vflag)
                vflag[S] = False
            else:
                S = np.empty(0, dtype=np.int64)
            # candidates: vertices off the input or in the system; every other row of r, g, d is 0
            off[S] = True
            C = np.flatnonzero(off)
            del off
            rC = u[C] - u_in[C]
            gC = rC.copy()
            dC = -rC
            dC[settled[C]] = 0.0
            dC[fixed[C]] = 0.0
            pS = np.searchsorted(C, S)  # rows of the system inside C
            loc[loc_S] = -1
            loc_S = S
            n_small = n_big = 0
            if act.size:
                va, gr = mesh.vols_grads(u, tv, kind)
                sa = va - TAU
                loc[S] = np.arange(S.size)
                if log and it == 0:
                    log(
                        f'   mu={mu:.0e}: {n_in} active simplices'
                        + (f' and {act.size - n_in} brought in' if act.size > n_in else '')
                        + f', {k * S.size} unknowns in the Newton system'
                    )
                w1 = kap * bar1(sa, s_hat)
                if act.size > n_in:
                    w1[n_in:] = 0.0  # brought in by the wide form: outside the barrier, no force
                if COMPILED and mesh.dim == 3 and k == 3:
                    # One compiled assembly on the free vertices of the system and its own
                    # solve (assemble_slots, solve_slots): the matrix of the branch below to
                    # rounding, without the COO path, the sparse algebra and the slices.
                    # A settled vertex is not an unknown. The active simplices around it whose
                    # vertices are all settled or fixed are not in the system, so its gradient
                    # and its rows would lack their terms while the merit counts them. It
                    # stays where it is at this step, and a mover beside it makes it live.
                    F = S[~(fixed[S] | settled[S])] if has_fixed else S[~settled[S]]
                    if F.size:
                        pF = np.searchsorted(C, F)
                        d2 = kap * bar2(sa, s_hat)
                        if act.size > n_in:
                            d2[n_in:] = w_ex  # ... and the weight that limits its compression
                        Hd, cols, gF = assemble_slots(mesh, u, tv, kind, gr, w1, d2, F, rC[pF])
                        dF, n_small, n_big = solve_slots(
                            Hd, cols, -gF, small, cg_max, rtol, stat, mg, mg_min, (F, mesh.shape)
                        )
                        if near and n_in and sa[:n_in].min() < near:
                            dF = complete_near_wall(
                                Hd, cols, -gF, dF, F, tv[:n_in], gr[:n_in], sa[:n_in], near
                            )
                        gC[pF] = gF.reshape(-1, 3)
                        dC[pF] = dF.reshape(-1, 3)
                        del Hd, cols, gF, dF, d2
                else:
                    cols = (k * loc[tv][:, :, None] + np.arange(k)[None, None, :]).ravel()
                    rows = np.repeat(np.arange(act.size), mesh.nv * k)
                    J = sp.csr_matrix(
                        (gr[:, :, comp].ravel(), (rows, cols)), shape=(act.size, k * S.size)
                    )
                    gS = rC[pS][:, comp].ravel() + J.T @ w1
                    # projected Newton: add the PSD part of kap * b'(s) * Hess V per simplex, the
                    # curvature of the volume that Gauss-Newton drops (see the module docstring).
                    # ponytail: one COO entry per (row, col) pair, 36 per triangle / 144 per tet;
                    # a full volume needs a matrix-free operator instead.
                    fi = (np.arange(mesh.nv)[:, None] * mesh.dim + comp[None, :]).ravel()
                    cm = cols.reshape(act.size, -1)
                    P = curvature(mesh, u, tv, kind, w1, cm, fi, k * S.size)
                    H = (
                        sp.identity(k * S.size, format='csr')
                        + J.T @ sp.diags(kap * bar2(sa, s_hat)) @ J
                        + P
                    ).tocsr()
                    stay = fixed[S] | settled[S] if has_fixed else settled[S]
                    if has_fixed or stay.any():  # fixed and settled vertices are not unknowns
                        fr = np.flatnonzero(np.repeat(~stay, k))
                        dS = np.zeros_like(gS)
                        if fr.size:
                            dS[fr], n_small, n_big = solve_blocks(
                                H[fr][:, fr].tocsr(), -gS[fr], small, cg_max, rtol, stat, k
                            )
                    else:
                        dS, n_small, n_big = solve_blocks(H, -gS, small, cg_max, rtol, stat, k)
                    gC[np.ix_(pS, comp)] = gS.reshape(-1, k)
                    dC[np.ix_(pS, comp)] = dS.reshape(-1, k)
                    del J, P, H, cols, rows, cm, gS, dS
                del gr, va, sa, w1, tv, kind  # not read again
            stat['newton'] += 1
            dmax = np.abs(dC).max(1)
            bad = ~np.isfinite(dmax)
            if bad.any():  # a linear solve broke down: these vertices stay put at this step
                print(
                    f'   the direction is not finite on {int(bad.sum())} vertices: they do not move at this step',
                    file=sys.stderr,
                    flush=True,
                )
                dC[bad] = 0.0
                dmax[bad] = 0.0
            pos = np.flatnonzero(dmax > 1e-13)
            A = C[pos]  # vertices that move
            if A.size == 0:
                why = 'nothing moves'
                break
            gA, dA, rA = gC[pos], dC[pos], rC[pos]
            del gC, dC, rC, C, pos, pS, S
            # regions: connected components of the moving vertices through shared tets
            tid = mesh.touching(A)
            tv_m, kind_m = mesh.simplices(tid)
            ncomp, vlab, tlab = regions(n, A, tv_m, (mesh, tid) if cells else None)
            if fast:
                v_old = vol[tid]
                s_old = v_old - TAU
            else:
                s_old = vol[tid] - TAU
            slope = np.bincount(vlab, weights=(gA * dA).sum(1), minlength=ncomp)  # per-region g.d
            if fast:
                # The merit before the step is the trial sums at length 0, compiled. The bits
                # hold: u + 0 * d is u (the direction is finite here, the bad entries were
                # zeroed above), so x - u_in is rA; the sign of a zero is lost only before a
                # square, and the squares and the sums run in NumPy's order.
                data, barr = np.zeros(ncomp), np.zeros(ncomp)
                obj_old = np.zeros(ncomp, dtype=bool)
                _region_terms(
                    np.ones(ncomp, dtype=bool), A, vlab, np.zeros(ncomp), u, u_in, dA, dA, False,
                    tlab, v_old, s_old, TAU, s_hat, kap, KEEP, data, barr, obj_old,
                )  # fmt: skip
                f_old = data + barr
                del v_old, obj_old  # v_old is 128 MB on the hard steps
            else:
                f_old = np.bincount(vlab, weights=0.5 * (rA**2).sum(1), minlength=ncomp) + barsum(
                    s_old, s_hat, kap, tlab, ncomp
                )
            done = -slope <= tol * (
                1.0 + f_old
            )  # Newton decrement small: retire the region for this level
            settled[A[done[vlab]]] = True
            alpha = np.where(done, 0.0, 1.0)
            if not alpha.any():
                why = 'retired'
                break
            av = alpha[vlab]
            ut[A] = u[A] + av[:, None] * dA
            # Lengths that a simplex of a region clearly refuses are not evaluated: the region
            # starts at the first length nothing clearly refuses (_refused_lengths), and from
            # there every length is evaluated as before, so no result changes.
            halv = np.zeros(
                ncomp, dtype=np.int64
            )  # halvings of each region, refused lengths included
            if COMPILED and mesh.dim == 3:
                if cells:  # along a step a condition is the weighted sum of its members' cubics
                    _crefused_threads(
                        u, ut, tv_m, kind_m, tlab, s_old, KEEP, SKIP_MAX, halv,
                        mesh.off, mesh.koff0, mesh.T, numba.get_num_threads(),
                    )  # fmt: skip
                else:
                    _refused_lengths(
                        u, ut, tv_m, kind_m, tlab, s_old, KEEP, SKIP_MAX, EDGE0, SIGN, halv
                    )
                if halv.any():
                    for j in range(int(halv.max())):
                        alpha[halv > j] *= 0.5  # halved one by one: the bits of the loop below
                    av = alpha[vlab]
                    ut[A] = u[A] + av[:, None] * dA
            v_try = vols_into(mesh, ut, tv_m, kind_m, np.empty(tid.size))
            check = alpha > 0  # regions whose trial point is new
            s_new = uA = f_new = vsel = tsel = None  # the first pass sets them, later passes update
            for trial in range(80):
                stat['trials'] += 1
                if fast:  # the sums and flags of the two branches below, compiled
                    if not trial:
                        uA = np.empty_like(dA)
                    data, barr = np.zeros(ncomp), np.zeros(ncomp)
                    redo = np.zeros(ncomp, dtype=bool)
                    _region_terms(
                        check if trial else np.ones(ncomp, dtype=bool), A, vlab, alpha, u, u_in,
                        dA, uA, True, tlab, v_try, s_old, TAU, s_hat, kap, KEEP, data, barr, redo,
                    )  # fmt: skip
                    if trial:
                        f_new[check] = (data + barr)[check]
                    else:
                        f_new = data + barr
                elif trial:  # only the regions tried again have changed: the same sums, bit for bit
                    s_new[tsel] = v_try[tsel] - TAU
                    uA[vsel] = u[A[vsel]] + av[vsel, None] * dA[vsel]
                    fp = np.bincount(
                        vlab[vsel],
                        weights=0.5 * ((uA[vsel] - u_in[A[vsel]]) ** 2).sum(1),
                        minlength=ncomp,
                    ) + barsum(s_new[tsel], s_hat, kap, tlab[tsel], ncomp)
                    f_new[check] = fp[check]
                    redo = np.zeros(ncomp, dtype=bool)
                    redo[np.unique(tlab[tsel][~(s_new[tsel] >= KEEP * s_old[tsel])])] = True
                else:
                    s_new = v_try - TAU
                    uA = u[A] + av[:, None] * dA
                    f_new = np.bincount(
                        vlab, weights=0.5 * ((uA - u_in[A]) ** 2).sum(1), minlength=ncomp
                    ) + barsum(s_new, s_hat, kap, tlab, ncomp)
                    redo = np.zeros(ncomp, dtype=bool)
                    redo[np.unique(tlab[~(s_new >= KEEP * s_old)])] = (
                        True  # a tet objects (a NaN objects too): its own region slows down
                    )
                redo |= ~(f_new <= f_old + 1e-4 * alpha * slope)  # no sufficient decrease (or NaN)
                redo &= check
                # A region whose length has reached 0 is back where it was and is not tried
                # again: its merit there can differ from the stored one in the last bit.
                redo &= alpha > 0
                if not redo.any():
                    break
                alpha[redo] *= 0.5
                halv[redo] += 1
                alpha[alpha < 1e-12] = 0.0
                check = redo
                vsel, tsel = redo[vlab], redo[tlab]
                av = alpha[vlab]
                ut[A[vsel]] = u[A[vsel]] + av[vsel, None] * dA[vsel]
                vols_into(mesh, ut, tv_m, kind_m, v_try, rows=np.flatnonzero(tsel))
            else:
                ut[A] = u[A]
                why = 'no length'
                break
            stat['trials'] += int(halv.max()) - trial  # the refused lengths were considered too
            if refine:
                # Halving ends within a half of the longest step the two tests allow. Refine
                # upward from the length a it accepted: a + a/2, then +- a/4, ...; every trial
                # is under the same two tests, and its merit may not be above the merit of the
                # step it would replace.
                base = alpha.copy()
                cand = (base > 0) & (base < 1)  # cut regions: a <= 1/2, so no trial reaches 1
                vsel, tsel = cand[vlab], cand[tlab]
                for j in range(refine if cand.any() else 0):
                    stat['trials'] += 1
                    a2 = np.where(cand, alpha + 0.5 ** (j + 1) * base, alpha)
                    av2 = a2[vlab]
                    ut[A[vsel]] = u[A[vsel]] + av2[vsel, None] * dA[vsel]
                    if not fast:
                        v2 = v_try.copy()
                    elif not j:  # one buffer a step: only its tsel rows are written and read
                        v2 = np.empty(tid.size)
                    if not j:  # tsel does not change in this loop: one index array a step
                        rows_cut = np.flatnonzero(tsel)
                    vols_into(mesh, ut, tv_m, kind_m, v2, rows=rows_cut)
                    # the cut regions only; elsewhere f2 is f_new, as the full sums gave it
                    if fast:
                        data, barr = np.zeros(ncomp), np.zeros(ncomp)
                        bad = np.zeros(ncomp, dtype=bool)
                        _region_terms(
                            cand, A, vlab, a2, u, u_in, dA, uA, False, tlab, v2, s_old, TAU, s_hat,
                            kap, KEEP, data, barr, bad,
                        )  # fmt: skip
                        f2 = np.where(cand, data + barr, f_new)
                    else:
                        uA2 = u[A[vsel]] + av2[vsel, None] * dA[vsel]
                        s2 = v2[tsel] - TAU
                        f2 = np.where(
                            cand,
                            np.bincount(
                                vlab[vsel],
                                weights=0.5 * ((uA2 - u_in[A[vsel]]) ** 2).sum(1),
                                minlength=ncomp,
                            )
                            + barsum(s2, s_hat, kap, tlab[tsel], ncomp),
                            f_new,
                        )
                        bad = np.zeros(ncomp, dtype=bool)
                        bad[np.unique(tlab[tsel][~(s2 >= KEEP * s_old[tsel])])] = (
                            True  # a simplex objects
                        )
                    bad |= ~(f2 <= f_old + 1e-4 * a2 * slope)  # no sufficient decrease (or NaN)
                    bad |= ~(f2 <= f_new)  # higher than at the step it would replace
                    ok = cand & ~bad
                    alpha = np.where(ok, a2, alpha)
                    if fast:
                        _take_sel(v_try, v2, ok, tlab)
                    else:
                        v_try[ok[tlab]] = v2[ok[tlab]]
                    f_new = np.where(ok, f2, f_new)
                rows_cut = None  # up to 128 MB on the hard steps: not kept into the next step
                av = alpha[vlab]
                uA = u[A] + av[:, None] * dA
            moved = av > 0
            if not moved.any():
                ut[A] = u[A]
                why = 'no step'
                break
            u[A] = uA
            full = A[(av == 1.0) & (loc[A] < 0)]
            u[full] = u_in[full]  # a full pure-data step lands exactly on the input
            off_in[A] = (u[A] != u_in[A]).any(1)
            ut[A] = u[A]
            vol[tid] = v_try
            low = (
                _low_after_c(low, tid, v_try, TAU, s_hat)
                if fast and tid.size
                else low_after(low, tid, v_try, s_hat)
            )
            if hold:
                # A region that is not retired and gained next to nothing, or could not step at
                # all, is stuck: the test that retires a region looks at what the Newton model
                # promises, a region whose step is cut to a ten-thousandth keeps a large
                # promise, and every vertex that shares a simplex with a mover is made live
                # again, so it would take microscopic steps and grow until the step cap. Its
                # vertices are held, as fixed vertices are, until the next level.
                flat = ~done & ((alpha == 0) | ((f_old - f_new) <= hold * tol * (1.0 + f_old)))
                if flat.any():
                    fixed[A[flat[vlab]]] = True
                    has_fixed = True
            if fast:
                _unsettle(settled, tv_m, tlab, alpha)
            else:
                settled[tv_m[alpha[tlab] > 0]] = (
                    False  # whatever shares a tet with a mover is live again
                )
            if log and (it < 3 or it % 5 == 4):
                log(
                    f'   t={time.perf_counter() - t0:7.1f}s mu={mu:.0e} it={it + 1:3d} moving={A.size:8d} system small/big={n_small}/{n_big} '
                    f'regions={ncomp:5d} (retired {int(done.sum())}, stepping {int((alpha > 0).sum())}, full {int((alpha == 1).sum())}) '
                    f'L2={np.linalg.norm(u - u_in):9.3f} min={vol.min():+.5f} cg={stat["cg"]}'
                    + (f' mg={stat["mg"]}' if stat['mg'] else '')
                )
        ended = dict(
            exit=why, held=int(fixed.sum()) - int(fixed0.sum()), smin=float(vol.min() - TAU)
        )
        if log:
            log(
                f'   mu={mu:.0e} ended after {stat["newton"] - n0} Newton steps: {why}'
                + (f', {ended["held"]} vertices held' if ended['held'] else '')
                + f', smallest slack {ended["smin"]:.1e}'
            )
        if on_level:
            on_level(
                mu, u.T.reshape(phi.shape).copy(), time.perf_counter() - t0, dict(stat, **ended)
            )
        if out_of_time:
            if log:
                log(
                    f'   budget of {budget:.0f}s reached inside mu={mu:.0e}: returning the current certified field'
                )
            break
    return u.T.reshape(phi.shape).copy()


def _again_if_refused(solve, what):
    """solve(), and again after MEM_WAIT seconds when the system refuses an allocation
    (MemoryError), MEM_TRIES times in all; the last refusal is raised. Seen 2026-11-20: another
    job filled the commit limit of a shared machine for five minutes, one array of 166 MB was
    refused in one worker, and a run of hours was lost. solve must be safe to call again.
    The wait is taken after the except block has ended, so the failed try's arrays are
    released while it waits."""
    for left in range(MEM_TRIES - 1, -1, -1):
        try:
            return solve()
        except MemoryError:
            if not left:
                raise
        # behind the except block: the traceback of the failed try, and with it the arrays its
        # frames hold, is released before the wait and not after it
        print(
            f'   {time.strftime("%H:%M:%S")} an allocation was refused in {what}: again in {MEM_WAIT:.0f}s ({left} more)',
            file=sys.stderr,
            flush=True,
        )
        time.sleep(MEM_WAIT)


def _move(src, dst):
    """os.replace(src, dst), again after FILE_WAIT seconds when the system refuses it
    (PermissionError: another program holds dst open), FILE_TRIES times in all; the last refusal is
    raised. For the record only: a few kB, which nobody holds for longer than a moment."""
    for left in range(FILE_TRIES - 1, -1, -1):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if not left:
                raise
            print(
                f'   {time.strftime("%H:%M:%S")} the move to {dst} was refused (another program holds the file open?): again in {FILE_WAIT:.0f}s ({left} more)',
                file=sys.stderr,
                flush=True,
            )
            time.sleep(FILE_WAIT)


def _drop_saved(npy, keep):
    """Remove the saved fields of this run (TAG.saved.*.npy beside npy) except the one called keep:
    fields of earlier levels that could not be moved, or what an interrupted report left. A file
    the system refuses to remove is left."""
    folder, tag = os.path.dirname(npy), os.path.basename(npy)[:-4]
    for f in glob.glob(os.path.join(glob.escape(folder), glob.escape(tag) + '.saved.*.npy')):
        if os.path.basename(f) != keep:
            try:
                os.remove(f)
            except OSError:
                pass


def _solve_slab(phi_blk, init_blk, lo, hi, mu, left, step_kw, sent=None, code=None):
    """One slab solve of fsp_slabs, at module level so that a worker process can run it: the
    planes lo..hi-1 of the block are free, every other plane of it is held. Returns the solved
    planes, the statistics of the level (empty when no time was left and nothing ran) and the
    wall of the solve in seconds. sent: time.time() when the solve was handed to a pool; the wait
    in the pool's queue counts against the budget; a wait after a refused allocation and the
    repeated solve do not (left is the same on every try). A refusal inside the solve is tried
    again here; one that comes after it (pickling the reply) is raised to the caller, which
    hands the slab over again (fsp_slabs). code: the CODE of the process that hands the solve to a
    pool; a worker whose own differs (this file changed on disk after the run started) refuses."""
    if code is not None and code != CODE:
        raise RuntimeError(
            f'this worker runs another version of the script ({CODE}) than the run that started it ({code}): the file changed on disk during the run; continue it with resume=1, and run long jobs from a copy of the script that does not change'
        )
    w0 = time.time()
    if sent is not None and left is not None:
        left -= w0 - sent
        if left <= 0:
            return None, {}, 0.0
    fixed = np.ones(phi_blk.shape[1:], dtype=bool)
    fixed[lo:hi] = False
    got = {}

    def collect(m, _out, _wall, s):
        if m != 'inflate':
            got.update(s)

    blk = _again_if_refused(
        lambda: fsp_local(
            phi_blk, mus=(mu,), init=init_blk, fixed=fixed, budget=left, on_level=collect, log=None, **step_kw
        ),
        f'a slab solve at mu={mu:g}',
    )  # fmt: skip
    return blk[:, lo:hi], got, time.time() - w0


def _longest_first(colour, last, off):
    """The order in which the solves of one colour are handed to a pool: the one expected to take
    longest first. A pool gives its free workers the solves in the order handed over, and in the
    order of the planes a colour often ends with one long solve and idle workers. The solves of a
    colour share no plane, so the order changes no result. colour: its slabs (z0, z1). last: the
    (z0, z1, wall) of the slab solves of the level before in this call, or empty; the cost of a slab
    is then the largest wall among those whose planes overlap it (0.0 when none does). off: per
    plane, the vertices that differ from the input; read only when last is empty, the cost is then
    its sum over the slab's planes. Returns indices into colour, the largest cost first, equal
    costs in the order of the planes."""
    if last:
        cost = [max((w for a, b, w in last if a < z1 and z0 < b), default=0.0) for z0, z1 in colour]
    else:
        cost = [int(off[z0:z1].sum()) for z0, z1 in colour]
    return sorted(range(len(colour)), key=lambda j: -cost[j])


def _has_result(fut):
    """A future that holds a result: done, not cancelled, no exception."""
    return fut is not None and fut.done() and not fut.cancelled() and fut.exception() is None


def fsp_slabs(
    phi, slab, mus=(0.05, 0.01, 0.002, 0.0004), budget=None, on_level=None, log=print, workers=1,
    resume=None, threads=None, **kw
):  # fmt: skip
    """The same problem for a 3D field, solved slab by slab along z (block coordinate descent).

    Per barrier level the planes are cut into slabs of `slab` planes. Each slab is solved by
    fsp_local at that level with every other plane held: the block is the slab plus one held plane
    on each side, and the result is pasted back. The cuts move by half a slab on every other level,
    so a plane next to a held plane at one level lies inside a slab at the next. Reason: one step
    length per connected region does not scale; at volume scale the folds of the whole field join
    into one region. Each slab solve certifies its own block (all simplex volumes above TAU) and
    a paste cannot break a simplex outside it. A resumed field is not checked as a whole, and
    planes that no solve reached (nothing left to solve, or the budget ended first) are returned
    as they were given: the caller vouches for them (the command line takes its census before it
    continues).

    slab: planes per slab (at least 2). budget: seconds; the current certified field is returned
    when it is used up (None or 0: no limit). on_level: called after the start ('inflate') and
    after each level, as in fsp_local; its statistics carry complete (False when the budget cut
    that level; a level for which no time was left is not reported). **kw: s_hat, inplane,
    conditions, start (start only for the start), and max_newton, tol, refine, hold, mg, mg_min, wide, near, cg_max, rtol, small
    (for the slab solves); any other keyword is refused before the start, and so is a
    conditions='all' that fsp_local refuses (inplane, wide above 0; the shape is refused by the
    start's own entry). Under conditions='all' each slab solve keeps all 35 conditions of every
    cell of its block above TAU, so a slab solve refuses a block that is not above TAU under all
    35 conditions and keeps it there; the count at the end of a command-line run (main) is the
    check of the whole field. workers: processes (default 1, sequential). Measured: the 48-plane sub-slab as two
    slabs of 24 ends at 103.281 against 103.302 for the whole field at once; on a typical band
    slabs of 24, 12 and 6 end within 0.14 % of each other; 24 is the thickness the measurements
    were made with. resume: (field, done, stat, used) of an earlier run, see below.

    The statistics of a level also carry slabs: one entry per slab solve of the level, in the
    order the slabs were pasted, with z ([z0, z1], the slab's planes) and newton, exit, held and
    smin of that solve (how it ended; see the module docstring). The log line of a slab ends
    with its exit and, when there are any, its held vertices.

    With workers above 1 the slabs of one colour (every second slab) are solved in that many
    processes at the same time. They share no plane, so the result is the one of the sequential
    order, bit for bit, provided every process runs the linear algebra library on one thread (the
    workers are started with the four variables of THREAD_VARS at 1; start the caller the same
    way to compare); the numba threads (threads=) change no bit. Each worker holds one block
    (the slab plus two planes), the caller holds the field. With a budget, a slab's wait in the
    pool's queue counts against it. The solves of a colour are handed to the pool longest first
    (the longest solve of the level before on the slab's planes; at the first level of a run the
    most vertices off the input), which changes no result. After a pool had to be rebuilt, the
    rest of that colour is handed over in the order of the planes.

    When the system refuses an allocation (MemoryError) in the start, in a slab solve, in a report
    or in the log line of a slab, the driver waits MEM_WAIT seconds and does that step again,
    MEM_TRIES times in all, then raises. A slab solve is repeated from its inputs, so the result
    does not change; on_level can therefore be called a second time for the same level if its
    first call ended in a MemoryError, and must leave nothing half done in that case. With
    workers, a refusal on the way to or from a worker (pickling the hand-over or the reply) hands
    that slab over again, and a pool that breaks (a worker died, or a reply could not be
    unpickled here) is replaced by a new one that is given every slab of the colour without a
    result; the same MEM_TRIES and MEM_WAIT apply per slab, and the last failure is raised.

    resume continues an earlier run: the certified field after `done` finished levels, the
    counters of the last report (newton, cg, mg, trials, complete) and the seconds that report gave
    as its wall. There is no start and no report of it, the finished levels are skipped, and the
    reports carry counters and walls that continue the earlier ones. The field is continued in
    place (copied only when its dtype or flags require it). It is not checked as a whole on
    entry: each slab solve checks its own block, so a field that is not certified is refused by
    the first solve that meets it. A run continued from the state after a finished level ends on
    the same field as the uninterrupted run, bit for bit, when the same version of this file
    continues it (the command line records the version with each level and reports a
    difference). With a budget, the seconds already used
    count against it. A state cut by its budget inside a level is refused.

    threads: the numba threads of the whole run (None: os.cpu_count(); capped and refused as
    in fsp_local, before the start). Each slab solve runs on threads // workers of them (at
    least 1), and the start, alone before the pool exists, on that count times workers (capped
    as in fsp_local). On the compiled path the log names both counts once (a resumed run, which
    has no start, the slab solves' only). It changes no result, bit for bit, so a resumed run
    may use another count.
    """
    if phi.ndim != 4:
        raise ValueError('fsp_slabs is for 3D fields (3, D, H, W)')
    if slab < 2:
        raise ValueError('slab must be at least 2 planes')
    if workers < 1:
        raise ValueError('workers must be at least 1')
    per = max(1, _threads_of(threads) // workers)  # the threads of each slab solve
    unknown = sorted(set(kw) - set(SLAB_KW))
    if unknown:
        raise TypeError(f'fsp_slabs() got an unexpected keyword argument {unknown[0]!r}')
    _mg_of(kw.get('mg'), 3, kw.get('inplane', False))  # refused here, not after the start
    if kw.get('mg_min') is not None and kw['mg_min'] < 0:
        raise ValueError('mg_min must be 0 or more')
    _wide_of(kw.get('wide'), 3, kw.get('inplane', False))  # refused here, not after the start
    _near_of(kw.get('near'), 3, kw.get('inplane', False))  # the same
    _conditions_of(
        kw.get('conditions', 'six'), 4, kw.get('inplane', False), kw.get('wide')
    )  # the same
    t0 = time.perf_counter()
    D, H, W = phi.shape[1:]
    start_kw = {key: kw[key] for key in ('s_hat', 'inplane', 'start', 'conditions') if key in kw}
    step_kw = {key: val for key, val in kw.items() if key != 'start'}
    step_kw['threads'] = per  # not in kw: never recorded
    if log and COMPILED:  # the NumPy path takes no threads
        start = '' if resume is not None else f'{_threads_of(per * workers)} for the start, '
        log(f'   threads: {start}{per} for each slab solve')
    if resume is None:
        u = _again_if_refused(
            lambda: fsp_local(phi, mus=(), log=log, threads=per * workers, **start_kw),
            'the start',
        )  # the start only: certified, no Newton step
        stat = dict(newton=0, cg=0, mg=0, trials=0, complete=True)
        done = 0
        if on_level:
            _again_if_refused(
                lambda: on_level('inflate', u.copy(), time.perf_counter() - t0, dict(stat)),
                'the report of the start',
            )
    else:  # an earlier run's state after `done` finished levels: no start, no report of it
        field, done, stat, used = resume
        if field.shape != phi.shape:
            raise ValueError(f'resume: the field has shape {field.shape}, the input {phi.shape}')
        if not 0 <= done <= len(mus):
            raise ValueError(f'resume: {done} finished levels for {len(mus)} levels')
        if not stat['complete']:
            raise ValueError('resume: the earlier run was cut by its budget inside a level')
        u, stat = np.require(field, np.float64, 'W'), {'mg': 0, **stat}  # continued in place
        t0 -= used  # the budget and the walls of the reports count the earlier seconds too
        if log:
            log(f'   resumed after {done} of {len(mus)} levels, {used:.0f}s used so far')
    if workers > 1:
        os.environ.update(dict.fromkeys(THREAD_VARS, '1'))  # read by the workers when they start
        # The workers read this when they import this file, so a caller that switched COMPILED at
        # run time gets the same path in the pool as in this process.
        os.environ['FSP_COMPILED'] = '1' if COMPILED else '0'
    out_of_time = False

    def new_pool():
        return ProcessPoolExecutor(workers, mp_context=get_context('spawn'))

    pool = new_pool() if workers > 1 else None

    def collected(tasks, order):
        """The solves of one colour in the pool, as (slab, result) in slab order, for tasks, a list
        of (slab, task or None), handed over in the order given (indices into tasks). A slab
        whose hand-over or result fails is handed over again; a broken pool is replaced first and
        every slab without a result is handed over to the new one."""
        nonlocal pool
        futs = [None] * len(tasks)
        again = [j for j in order if tasks[j][1]]  # to hand over: at first, every task
        sent = time.time()  # the first hand-over: its wait in the queue counts against a budget
        for i, (z, t) in enumerate(tasks):
            res = None
            if t:
                for left in range(MEM_TRIES - 1, -1, -1):
                    try:
                        # submit queues the work before it starts a worker, so a hand-over that
                        # fails there may still be solved once more by the pool; that result is
                        # dropped.
                        while again:  # an index leaves the list once its hand-over has succeeded
                            futs[again[0]] = pool.submit(
                                _solve_slab, *tasks[again[0]][1], sent, CODE
                            )
                            del again[0]
                        res = futs[i].result()
                        break
                    except (MemoryError, OSError, BrokenProcessPool) as err:
                        if not left:
                            raise
                        broke = isinstance(err, BrokenProcessPool)
                        bad = tasks[again[0]][0] if again else z  # the slab that failed
                        what = (
                            f'the pool of workers broke ({err}): a new pool in {MEM_WAIT:.0f}s, the slabs without a result are handed over again ({left} more)'
                            if broke
                            else f'an allocation was refused on the way to or from a worker (slab z[{bad[0]},{bad[1]})): handed over again in {MEM_WAIT:.0f}s ({left} more)'
                            + (
                                ''
                                if isinstance(err, MemoryError)
                                else f': {type(err).__name__}: {err}'
                            )
                        )
                        print(f'   {time.strftime("%H:%M:%S")} {what}', file=sys.stderr, flush=True)
                        time.sleep(MEM_WAIT)
                        sent = None  # a wait after a failure does not count against a budget
                        if broke:
                            pool.shutdown(wait=False, cancel_futures=True)
                            pool = new_pool()
                            again = [
                                j
                                for j in range(i, len(tasks))
                                if tasks[j][1] and not _has_result(futs[j])
                            ]
                        elif not again:  # the failure came from this slab's result
                            again = [i]
            yield z, res

    last = []  # (z0, z1, wall) of the slab solves of the level before in this call
    off = None  # per plane, the vertices off the input; made at the first level of a pooled call
    try:
        for level, mu in enumerate(mus):
            if level < done:
                continue
            first = (
                slab // 2 if level % 2 else slab
            )  # the cuts move by half a slab on every other level
            cuts = [0, *range(first, D, slab), D]
            slabs = list(zip(cuts[:-1], cuts[1:]))
            ran = False  # a slab of this level was solved, at least in part
            ended = []  # how each slab solve of this level ended, in the order of the pastes
            walls = []  # (z0, z1, wall) of each slab solve of this level
            if pool is not None and not last:
                off = np.array(
                    [np.count_nonzero((u[:, z] != phi[:, z]).any(0)) for z in range(D)]
                )  # plane by plane: no array of the volume's size

            def task(z0, z1, mu=mu):
                """The arguments of one slab solve; None when the budget is used up."""
                left = None if not budget else budget - (time.perf_counter() - t0)
                if left is not None and left <= 0:
                    return None
                a, b = (
                    max(z0 - 1, 0),
                    min(z1 + 1, D),
                )  # one held plane on each side where there is one
                return phi[:, a:b], u[:, a:b], z0 - a, z1 - a, mu, left, step_kw

            for colour in (slabs[0::2], slabs[1::2]):  # every second slab, then the others
                if pool is None:  # one at a time; the budget is read just before each solve
                    solved = (
                        (z, _solve_slab(*t) if t else None) for z in colour for t in [task(*z)]
                    )
                else:  # at the same time: the slabs of one colour share no plane
                    # A refusal can reach this process in three places: the hand-over is pickled in
                    # the pool's feeder thread, a worker pickles its reply, and the reply is
                    # unpickled here (that one breaks the pool); collected() handles all three.
                    # A task's views of phi and u are pickled late, after earlier pastes of this
                    # colour, which is safe: the slabs of one colour write disjoint planes.
                    tasks = [(z, t) for z in colour for t in [task(*z)]]
                    solved = collected(tasks, _longest_first(colour, last, off))
                for (z0, z1), res in solved:
                    planes, got, wall = res or (None, {}, 0.0)
                    if got:  # this slab was solved, at least in part
                        ran = True
                        u[:, z0:z1] = planes
                        walls.append((z0, z1, wall))
                        for key in ('newton', 'cg', 'mg', 'trials'):
                            stat[key] += got[key]
                        ended.append(
                            dict(
                                z=[z0, z1],
                                **{k: got[k] for k in ('newton', 'exit', 'held', 'smin')},
                            )
                        )
                        if log:  # only the log line is tried again: the paste and counters ran once
                            _again_if_refused(
                                lambda: log(
                                    f'   t={time.perf_counter() - t0:7.1f}s mu={mu:.0e} slab z[{z0},{z1}): newton {got["newton"]} '
                                    f'cg {got["cg"]}'
                                    + (f' mg {got["mg"]}' if got['mg'] else '')
                                    + f' L2={np.linalg.norm(u[:, z0:z1] - phi[:, z0:z1]):9.3f} wall {wall:.0f}s'
                                    + f' ended: {got["exit"]}'
                                    + (f', {got["held"]} held' if got['held'] else '')
                                ),
                                'the log line of a slab',
                            )
                    if (
                        not got or not got['complete']
                    ):  # the budget ended before or inside this slab
                        out_of_time = True
                        if pool is None:
                            break  # nothing further is started; in a pool the others have already run
                if out_of_time:
                    break
            last = walls
            if out_of_time:
                stat['complete'] = False
            if on_level and ran:
                _again_if_refused(
                    lambda mu=mu, ended=ended: on_level(
                        mu, u.copy(), time.perf_counter() - t0, dict(stat, slabs=ended)
                    ),
                    f'the report of mu={mu:g}',
                )
            if out_of_time:
                if log:
                    log(
                        f'   budget of {budget:.0f}s reached {"inside" if ran else "before"} mu={mu:.0e}: '
                        'returning the current certified field'
                    )
                break
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    return u


def _saved_run(js, npy, head, phi, mus, census):
    """The state an earlier run of the slab driver left behind, for resume=1: its records (js),
    (field, finished levels, counters, seconds used) from its field, and the path that field was
    read from (npy, or a saved file when npy was held open by another program). The field of a
    record is the file it names in 'field' when that exists, else npy. Leaves with one line when
    the pair is not the state after a finished level of THIS run: another input, other options,
    levels that are not the first ones asked for, a last level cut by its budget, or a field that
    is not the one of the last record (its census is taken again and compared). A record written
    before the options were recorded holds none and is taken with a line that says so. A record
    under its temporary name (js + '.tmp': the run ended before or inside its move, or the move
    stayed refused) is tried first and taken when it and its field pass the census; it is moved
    into place once the other checks have passed too. Nothing is moved or removed before every
    check has passed."""
    folder = os.path.dirname(npy)

    def field_of(rec):
        f = os.path.join(folder, rec['field']) if rec.get('field') else npy
        return f if os.path.exists(f) else npy

    def census_ok(field, last):
        now = census(phi, field) if field.shape == phi.shape else None
        return not (
            now is None
            or any(now[k] != last[k] for k in ('folds', 'below_zero', 'floor'))
            or any(abs(now[k] - last[k]) > 1e-9 * abs(last[k]) for k in ('l2', 'l1'))
        )

    src = field = None
    if os.path.exists(js + '.tmp'):
        try:  # any failure to read, a half-written file included, means: not this one
            with open(js + '.tmp') as fh:
                old = json.load(fh)
            fpath = field_of(old)
            field = np.load(fpath)
            if census_ok(field, old['levels'][-1]):
                src = js + '.tmp'
        except (
            FileNotFoundError,
            ValueError,
            EOFError,
            KeyError,
            IndexError,
            TypeError,
        ):  # not a MemoryError, and not another OSError (a refusal to read may pass)
            pass
        if src is None:
            print(
                f'resume: {js}.tmp is not the record of a finished report (damaged, or not its field): passed over',
                flush=True,
            )
    if src is None:
        field = None
        if not os.path.exists(js):
            sys.exit(f'resume: {js} and {npy} must both exist')
        src = js
        with open(js) as fh:
            old = json.load(fh)
        fpath = field_of(old)
        if not os.path.exists(fpath):
            sys.exit(f'resume: {js} and {fpath} must both exist')
    recs = old['levels']
    # The head's smallest volume comes from the package's certificate kernel, whose compiled and
    # NumPy versions differ in the last bit: a record made before numba was installed would
    # otherwise be refused as another input.
    if any(old[k] != head[k] for k in ('shape', 'folds_in', 'below_zero_in')) or (
        abs(old['min_vol_in'] - head['min_vol_in']) > 1e-9 * abs(head['min_vol_in'])
    ):
        sys.exit(f'resume: {src} is the record of another input')
    if 'opts' not in old and head['opts'].get('conditions') == 'all':
        sys.exit(
            f'resume: {src} holds no options (written before they were recorded), so it was made under the six: it is not continued under conditions=all'
        )
    if 'opts' not in old:
        print(
            f'resume: {src} holds no options (written before they were recorded): continuing with the ones given now',
            flush=True,
        )
    elif {
        k: v
        for k, v in old['opts'].items()
        if k not in ('refine', 'hold', 'mg', 'mg_min', 's_floor', 'wide', 'near')
    } != {
        k: v
        for k, v in head['opts'].items()
        if k not in ('refine', 'hold', 'mg', 'mg_min', 's_floor', 'wide', 'near')
    }:  # these are compared through the settings, once `done` is known
        sys.exit(f'resume: {src} was made with other options: {old["opts"]} against {head["opts"]}')
    done, last = len(recs) - 1, recs[-1]
    if recs[0]['mu'] != 'inflate' or [r['mu'] for r in recs[1:]] != list(mus[:done]):
        sys.exit(f'resume: the levels in {src} are not the first levels asked for')
    if not last['complete']:
        sys.exit(
            f'resume: the last level in {src} was cut by its budget: its field is not the state after a finished level'
        )
    # The record of a level names the code that made it; one from before that has no name.
    if last.get('code') != CODE:
        print(
            f'resume: the last level in {src} was made by another version of this script ({last.get("code", "not recorded")}, this one is {CODE}): the levels still to run may differ from an uninterrupted run',
            flush=True,
        )
    # The start does not depend on these, so a record that holds only it is continued as is.
    if done > 0:
        # A record from before a setting was recorded was made without it.
        old_settings = dict(old.get('settings', {}))
        floor = old_settings.pop('s_floor', 0)  # a floor on the slack no longer exists
        if floor != 0:
            print(
                f'resume: {src} was made with a floor on the slack (s_floor={floor}), which this version does not have: the levels still to run are made without it and may differ from an uninterrupted run',
                flush=True,
            )
        was = {
            'refine': 0,
            'hold': 0,
            'mg': 0,
            'mg_min': 0,
            'wide': 0,
            'near': 0,
            **old_settings,
        }
        now = head['settings']
        if was != now:
            sys.exit(
                f'resume: {src} was made with refine={was["refine"]} hold={was["hold"]} mg={was["mg"]} mg_min={was["mg_min"]} wide={was["wide"]} near={was["near"]}, this run has refine={now["refine"]} hold={now["hold"]} mg={now["mg"]} mg_min={now["mg_min"]} wide={now["wide"]} near={now["near"]}: add refine={was["refine"]} hold={was["hold"]} mg={was["mg"]} mg_min={was["mg_min"]} wide={was["wide"]} near={was["near"]} to continue it as it was started'
            )
        # A record without the key was made on the NumPy path.
        if old.get('compiled', False) != COMPILED:
            print(
                f'resume: {src} was made with compiled={old.get("compiled", False)}, this run has compiled={COMPILED}: the levels still to run differ from an uninterrupted run at rounding level',
                flush=True,
            )
    if field is None:
        try:
            field = np.load(fpath)
        except (ValueError, EOFError) as err:  # a MemoryError propagates
            sys.exit(f'resume: {fpath} cannot be read as a field ({err}): nothing was changed')
        if not census_ok(field, last):
            sys.exit(f'resume: {fpath} is not the field of the last record in {src}')
    if src != js:
        print(
            f'resume: finishing the report of level {last["mu"]} (its record was still under its temporary name)',
            flush=True,
        )
        _move(src, js)  # the commit of that report, now that the record is known to be the field's
    elif os.path.exists(js + '.tmp'):  # a record that was passed over: not a field file
        try:
            os.remove(js + '.tmp')
        except OSError:
            pass
    if fpath != npy:
        try:
            os.replace(fpath, npy)
            fpath = npy
        except PermissionError:
            pass  # still held: the record names the field, and main says where it is
    _drop_saved(npy, os.path.basename(fpath))
    return (
        recs,
        (
            field,
            done,
            {
                **{k: last[k] for k in ('newton', 'cg', 'trials', 'complete')},
                'mg': last.get('mg', 0),
            },
            last['wall_s'],
        ),
        fpath,
    )


SLAB_KW = (
    's_hat', 'inplane', 'start', 'max_newton', 'tol', 'refine', 'hold', 'mg', 'mg_min', 'wide',
    'near', 'cg_max', 'rtol', 'small', 'conditions',
)  # fmt: skip  # what fsp_slabs hands on to fsp_local

# the names main() reads from the command line
OPTIONS = frozenset([
    'mus', 's_hat', 'max_newton', 'tol', 'refine', 'hold', 'cg', 'rtol', 'small', 'mg', 'mg_min',
    'wide', 'near', 'start', 'inplane', 'budget', 'snap_every', 'slab', 'workers', 'resume', 'out',
    'conditions', 'threads',
])  # fmt: skip

# the counts of other_measures.measure and whole_cell.count that must be 0 at the end of a run
# under conditions='all': voxels with a central-difference Jacobian <= 0; cells failing the six,
# with a corner <= 0, failing the central pair, failing the ten; whole cell: folded at a corner,
# folded only inside, undecided
TESTS_ZERO = (
    'cd_nonpos', 'kuhn_nonpos', 'corner_cells', 'central_cells', 'ten_cells', 'fold_corner',
    'fold_inside', 'und',
)  # fmt: skip


def main():
    from fsp_probe import census  # same certificate / move census as the baseline probe

    path, tag = sys.argv[1], sys.argv[2]
    kv = dict(a.split('=', 1) for a in sys.argv[3:])
    unknown = sorted(set(kv) - OPTIONS)
    if unknown:
        sys.exit(f'unknown option {unknown[0]}=: the options are {" ".join(sorted(OPTIONS))}')
    mus = tuple(float(m) for m in kv.get('mus', '0.05,0.01,0.002,0.0004').split(','))
    threads = int(kv['threads']) if 'threads' in kv else None  # changes no result: not recorded
    out_dir = kv.get('out', 'benchmarks/output/feasible_side_local')
    os.makedirs(out_dir, exist_ok=True)
    if os.path.abspath(path) == os.path.abspath(os.path.join(out_dir, tag + '.npy')):
        sys.exit('the output would overwrite the input: choose another tag or out=')
    js, npy = (os.path.join(out_dir, tag + ext) for ext in ('.json', '.npy'))
    if 'slab' in kv:  # before anything is loaded or written
        if kv.get('resume', '0') not in ('0', '1'):
            sys.exit(
                f'resume={kv["resume"]}: give resume=1 to continue the saved run or resume=0 to start afresh'
            )
        if 'resume' not in kv and os.path.exists(js):
            sys.exit(
                f'{js} exists: a run was saved here; add resume=1 to continue it, or resume=0 to start afresh (its files are replaced at the first report)'
            )
    phi = np.load(path).astype(np.float64)
    if phi.ndim != 4:
        sys.exit('the command line handles 3D (3, D, H, W) fields only')
    try:  # before a record or a field is written
        cells = _conditions_of(
            kv.get('conditions', 'six'),
            phi.ndim,
            kv.get('inplane', '0') == '1',
            float(kv['wide']) if 'wide' in kv else None,
        )
        mesh = MeshCell(phi.shape[1:]) if cells else None  # its min_vol is a level's min_cond
    except ValueError as err:
        sys.exit(str(err))
    if cells:  # a broken import ends the run now, before anything is computed
        import other_measures
        import whole_cell
    c0 = census(phi, phi)
    head = dict(
        tag=tag,
        path=path,
        shape=list(map(int, phi.shape[1:])),
        folds_in=c0['folds'],
        below_zero_in=c0['below_zero'],
        min_vol_in=c0['min_vol'],
        compiled=COMPILED,
        code=CODE,
    )
    print(json.dumps(head), flush=True)
    levels = []
    where = {'field': npy}  # the file that holds the field of the last report

    def finish():
        def not_it():
            print(
                f'the result is whole in {where["field"]}, and {npy} is NOT it (another program holds that file open): with slab=, the same command with resume=1 puts the result in place once the file is free',
                file=sys.stderr,
                flush=True,
            )

        if cells:  # the result under every test, by code that shares nothing with these kernels
            f = np.load(where['field'], mmap_mode='r')
            tot, mins = other_measures.measure(f)
            n, lo = whole_cell.count(f)
            del f  # a memory map holds its file open, and the system then refuses to replace it
            tests = {**tot, **{'min_' + k: v for k, v in mins.items()}, **n, 'min_bernstein': lo}
            with open(js + '.tmp', 'w') as fh:  # written as a level's record is
                json.dump(
                    dict(head, field=os.path.basename(where['field']), levels=levels, tests=tests),
                    fh,
                    indent=1,
                )
                fh.flush()
                os.fsync(fh.fileno())
            _move(js + '.tmp', js)
            failed = [f'{k}={tests[k]}' for k in TESTS_ZERO if tests[k]]
            if failed:  # before the check of a held file: a failed count wins over status 3
                print(
                    f'{tag} does NOT pass every test: {", ".join(failed)}',
                    file=sys.stderr,
                    flush=True,
                )
                if where['field'] != npy:
                    not_it()
                sys.exit(4)
            print(
                f'{tag} passes the six, the ten, the usual check and the whole-cell test: smallest Jacobian '
                f'{mins["cd"]:+.4f} (central differences), {mins["kuhn"]:+.5f} (the six), '
                f'{mins["corner"]:+.4f} (corners), {mins["central"]:+.4f} (central pair), '
                f'{lo:+.4f} (Bernstein coefficient)',
                flush=True,
            )
        if where['field'] != npy:
            not_it()
            sys.exit(3)

    def on_level(mu, out, wall, stat):
        # the census comes first on purpose: a refused allocation there leaves nothing half done
        # and fsp_slabs makes the report again
        rec = dict(mu=mu, wall_s=wall, code=CODE, **stat, **census(phi, out))
        if cells:  # the smallest of the 35 conditions, also before anything is written
            rec['min_cond'] = min_vol(mesh, np.ascontiguousarray(out.reshape(3, -1).T))
        if rec['folds'] != 0 or (cells and rec['min_cond'] < THR):
            # never overwrite the last certified field with one that fails
            np.save(os.path.join(out_dir, tag + '_FAILED.npy'), out)
            raise AssertionError(rec)
        # The field goes under a new name and the record is moved onto js: that move is the commit,
        # from then on the run is js and the file it names. Nothing here replaces or removes an
        # existing field file, which the system refuses while another program (a backup client)
        # holds it open. A run that ends before the commit leaves the state of the level before.
        fd, saved = tempfile.mkstemp(prefix=tag + '.saved.', suffix='.npy', dir=out_dir)
        os.close(fd)
        with open(saved, 'wb') as fh:  # flushed to the disk before the commit move
            np.save(fh, out)
            fh.flush()
            os.fsync(fh.fileno())
        with open(js + '.tmp', 'w') as fh:
            json.dump(
                dict(head, field=os.path.basename(saved), levels=[*levels, rec]), fh, indent=1
            )
            fh.flush()
            os.fsync(fh.fileno())
        _move(js + '.tmp', js)
        try:
            os.replace(saved, npy)
            where['field'] = npy
        except PermissionError:  # held open: the field stays where it is, the record names it
            where['field'] = saved
            print(
                f'   {time.strftime("%H:%M:%S")} {npy} is held open by another program: the field of this level stays in {saved} (the record names it)',
                file=sys.stderr,
                flush=True,
            )
        _drop_saved(npy, os.path.basename(saved))
        print(
            f'{tag} level {mu} DONE t={wall:.0f}s: folds {rec["folds"]} / <=0 {rec["below_zero"]} / floor {rec["floor"]}, '
            f'min {rec["min_vol"]:+.5f} | L2 {rec["l2"]:.3f} L1 {rec["l1"]:.1f} | moved >0.5px {100 * rec["frac_gt_0p5"]:.2f}% '
            f'>1e-3px {100 * rec["frac_gt_1e3"]:.2f}% exactly-unmoved {100 * rec["frac_unmoved"]:.1f}% | newton {stat["newton"]} cg {stat["cg"]}'
            + (f' mg {stat["mg"]}' if stat['mg'] else '')
            + (f' | all conditions min {rec["min_cond"]:+.5f}' if cells else ''),
            flush=True,
        )
        levels.append(
            rec
        )  # after the print: a report made a second time must not add a second record

    if 'workers' in kv and 'slab' not in kv:
        sys.exit('workers needs slab (only the slab driver has solves to run side by side)')
    if 'resume' in kv and 'slab' not in kv:
        sys.exit('resume needs slab (only the slab driver saves a state it can continue from)')
    if 'slab' in kv:
        if int(kv.get('snap_every', 0)):
            sys.exit(
                'snap_every cannot be used with slab (the slab driver reports after each level only)'
            )
        kw = {}
        for key, name, conv in [
            ('s_hat', 's_hat', float), ('max_newton', 'max_newton', int), ('tol', 'tol', float),
            ('refine', 'refine', int), ('hold', 'hold', float),
            ('mg', 'mg', int), ('mg_min', 'mg_min', int),
            ('wide', 'wide', float), ('near', 'near', float),
            ('cg', 'cg_max', int), ('rtol', 'rtol', float), ('small', 'small', int),
            ('inplane', 'inplane', lambda v: v == '1'), ('start', 'start', str),
        ]:  # fmt: skip
            if key in kv:
                kw[name] = conv(kv[key])
        if cells:  # only 'all' is recorded: a record without it is a run under the six
            kw['conditions'] = 'all'
        # as a record holds them (lists, not tuples), so that a later resume=1 can compare
        head['opts'] = json.loads(json.dumps(dict(mus=mus, slab=int(kv['slab']), **kw)))
        try:
            mg = _mg_of(kw.get('mg'), 3, kw.get('inplane', False))
            wide = _wide_of(kw.get('wide'), 3, kw.get('inplane', False))
            near = _near_of(kw.get('near'), 3, kw.get('inplane', False))
        except ValueError as err:
            sys.exit(str(err))
        if kw.get('mg_min', 0) < 0:
            sys.exit('mg_min must be 0 or more')
        head['settings'] = dict(
            refine=kw.get('refine', Mesh3.refine),
            hold=kw.get('hold', Mesh3.hold),
            mg=mg,
            mg_min=kw.get('mg_min', MG_MIN) if mg else 0,
            wide=wide,
            near=near,
        )
        resume = None
        if kv.get('resume') == '1':
            if os.path.exists(js) or os.path.exists(npy):
                recs, resume, where['field'] = _saved_run(js, npy, head, phi, mus, census)
                levels.extend(recs)
            else:
                print(f'resume: nothing saved in {out_dir} yet: starting', flush=True)
        fsp_slabs(
            phi,
            int(kv['slab']),
            mus=mus,
            budget=float(kv['budget']) if 'budget' in kv else None,
            on_level=on_level,
            log=lambda s: print(s, flush=True),
            workers=int(kv.get('workers', 1)),
            resume=resume,
            threads=threads,
            **kw,
        )
        finish()
        return
    fsp_local(
        phi,
        mus=mus,
        s_hat=float(kv['s_hat']) if 's_hat' in kv else None,
        max_newton=int(kv.get('max_newton', 60)),
        tol=float(kv['tol']) if 'tol' in kv else None,
        refine=int(kv['refine']) if 'refine' in kv else None,
        hold=float(kv['hold']) if 'hold' in kv else None,
        mg=int(kv['mg']) if 'mg' in kv else None,
        mg_min=int(kv['mg_min']) if 'mg_min' in kv else None,
        wide=float(kv['wide']) if 'wide' in kv else None,
        near=float(kv['near']) if 'near' in kv else None,
        cg_max=int(kv.get('cg', 200)),
        rtol=float(kv.get('rtol', 1e-4)),
        small=int(kv.get('small', 1500)),
        inplane=kv.get('inplane', '0') == '1',
        budget=float(kv['budget']) if 'budget' in kv else None,
        snap_every=int(kv.get('snap_every', 0)),
        start=kv.get('start', 'identity'),
        on_level=on_level,
        log=lambda s: print(s, flush=True),
        conditions='all' if cells else 'six',
        threads=threads,
    )
    finish()


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
