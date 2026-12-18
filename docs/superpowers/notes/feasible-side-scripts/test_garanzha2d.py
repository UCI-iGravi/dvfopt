import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import garanzha2d as g2
from test_fsp_scripts import bump

REF = Path('benchmarks/output/untangler_ref/invertible-maps/python/untangle.py')


def ringzero(phi):
    out = phi.copy()
    out[:, 0] = out[:, -1] = 0
    out[:, :, 0] = out[:, :, -1] = 0
    return out


def ring_ids(shape):
    r = np.ones(shape, dtype=bool)
    r[1:-1, 1:-1] = False
    return np.flatnonzero(r)


@pytest.mark.parametrize('units', ['listing', 'index'])
def test_pack_round_trip(units):
    phi = np.random.default_rng(0).normal(0, 0.6, (2, 6, 7))
    U, s = g2.pack(phi, units)
    np.testing.assert_allclose(g2.unpack(U, (6, 7), s), phi, rtol=0, atol=1e-12)


def test_identity_costs_two_per_corner_and_is_stationary():
    U, _ = g2.pack(np.zeros((2, 6, 7)))
    F, G = g2.energy(U, (6, 7), eps=0.0)
    assert F == pytest.approx(2.0 * 4 * 5 * 6, rel=1e-12) and np.abs(G).max() < 1e-9  # noqa: SIM300


def test_gradient_matches_finite_differences_and_the_ring_is_locked():
    phi = ringzero(bump(12, sig=1.5))  # 4 cells below 0.01
    U, _ = g2.pack(phi, 'index')  # unit cells, so every scale in this test is of order 1
    F, G = g2.energy(U, (12, 12), eps=0.1)
    ring = ring_ids((12, 12))
    assert not G[ring].any() and not G[ring + 144].any()
    free = np.setdiff1d(np.arange(288), np.concatenate([ring, ring + 144]))
    for i in np.random.default_rng(1).choice(free, 20, replace=False):
        Up, Um = U.copy(), U.copy()
        Up[i] += 1e-6
        Um[i] -= 1e-6
        fd = (g2.energy(Up, (12, 12), 0.1)[0] - g2.energy(Um, (12, 12), 0.1)[0]) / 2e-6
        assert abs(fd - G[i]) <= 1e-5 * max(1.0, abs(G[i]))


def test_untangle_keeps_the_ring_and_reports_success():
    phi = ringzero(bump(16, sig=2.0))  # 20 cells below 0.01
    out, rec = g2.untangle_vec(phi)
    ring = ring_ids((16, 16))
    np.testing.assert_allclose(out.reshape(2, -1)[:, ring], 0.0, rtol=0, atol=1e-12)
    assert (
        rec['outers_done'] == 10
        and not rec['hit_cap']
        and rec['own_success'] == (rec['mindet'] > 0)
    )


def test_a_capped_run_returns_what_it_has():
    phi = ringzero(bump(16, sig=2.0))
    out, rec = g2.untangle_vec(phi, cap_s=0.0)
    assert rec['hit_cap'] and rec['outers_done'] == 0
    np.testing.assert_array_equal(out, phi)


@pytest.mark.filterwarnings('ignore::PendingDeprecationWarning')
@pytest.mark.skipif(not REF.exists(), reason='needs the reference listing')
def test_the_transcription_equals_the_published_listing():
    phi = ringzero(bump(8, sig=1.0))  # 4 cells below 0.01, 49 quads: seconds in the interpreter
    out_ref, ns = g2.run_listing(phi, REF)
    rng = np.random.default_rng(3)
    for _ in range(5):
        U = ns['mesh'].x + 1e-3 * rng.normal(size=128)
        F_ref, G_ref = ns['energy'](U)
        F, G = g2.energy(U, (8, 8), ns['eps'])
        assert F == pytest.approx(F_ref, rel=1e-10)  # noqa: SIM300
        np.testing.assert_allclose(G, G_ref, rtol=0, atol=1e-8 * np.abs(G_ref).max())
    out, rec = g2.untangle_vec(phi)
    assert rec['own_success'] == (g2.min_det(g2.pack(out_ref)[0], (8, 8)) > 0)
    print('max |transcription - listing| in px:', np.abs(out - out_ref).max())
    assert np.abs(out - out_ref).max() < 1e-8


def folded_7x9():
    """(2, 7, 9) [dy, dx]: a radial pull that folds the middle of a non-square grid; zero ring."""
    y, x = np.mgrid[0:7, 0:9].astype(float)
    g = 1.6 * np.exp(-((y - 3.0) ** 2 + (x - 4.0) ** 2) / (2 * 1.2**2))
    return ringzero(np.stack([-g * (y - 3.0), -g * (x - 4.0)]))


@pytest.mark.skipif(not REF.exists(), reason='needs the reference listing')
@pytest.mark.filterwarnings('ignore::PendingDeprecationWarning')
def test_parity_at_a_folded_state_on_a_non_square_grid():
    phi = folded_7x9()
    U0, s = g2.pack(phi)
    mindet0 = g2.min_det(U0, (7, 9))
    assert mindet0 < 0  # the input is folded: the regularised branch of chi is exercised
    eps0 = np.sqrt(
        1e-6**2 + 0.04 * min(mindet0, 0) ** 2
    )  # the listing's rule, first outer iteration
    out_ref, ns = g2.run_listing(phi, REF)
    ns['eps'] = eps0  # the listing's energy reads this global when it is called
    F_ref, G_ref = ns['energy'](U0)
    F, G = g2.energy(U0, (7, 9), eps0)
    assert pytest.approx(F_ref, rel=1e-10) == F
    np.testing.assert_allclose(G, G_ref, rtol=0, atol=1e-8 * np.abs(G_ref).max())
    out, rec = g2.untangle_vec(phi)
    assert rec['own_success'] == (g2.min_det(g2.pack(out_ref)[0], (7, 9)) > 0)
    print('7x9 max |transcription - listing| in px:', np.abs(out - out_ref).max())
