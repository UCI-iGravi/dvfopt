import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import compare_garanzha_2d as cg
from test_fsp_scripts import bump
from test_garanzha2d import ringzero


def test_eligible_needs_folds_and_a_clean_ring():
    assert cg.eligible(ringzero(bump(24)))  # folds in the middle, clean ring
    assert not cg.eligible(np.zeros((2, 12, 12)))  # nothing to fix
    bad = ringzero(bump(24))
    bad[1, 0, 5] = 3.0  # drag a border vertex across its neighbours
    assert not cg.eligible(bad)


def test_extras_of_an_unchanged_field():
    phi = ringzero(bump(24))
    e = cg.extras(phi, phi.copy())
    assert e['ring_max_move'] == 0.0 and e['rel_move'] == 0.0 and e['new_folds'] == 0
    assert e['distortion_mean'] == float('inf')  # the input is folded


def test_extras_measure_the_ring_and_the_identity():
    phi = ringzero(bump(24))
    e = cg.extras(phi, np.zeros_like(phi))
    assert e['distortion_mean'] == pytest.approx(2.0)
    assert e['rel_move'] == pytest.approx(1.0, abs=0.05)
    moved = phi.copy()
    moved[0, 0, 3] += 0.25
    assert cg.extras(phi, moved)['ring_max_move'] == 0.25


def test_table_builds_from_a_capped_record():
    rec = dict(
        case='x', method='garanzha', hit_cap=True, own_success=False, wall_s=3600.0, certified=False,
        bilinear_n_neg_final=3, bilinear_n_below_final=5, bilinear_min_final=-0.2, l2_move=1.0,
        rel_move=0.5, ring_max_move=0.0, distortion_mean=float('inf'), new_folds=0,
        moved_frac_0p5px=0.1, move_p95_px=2.0, bilinear_n_below_init=9,
    )  # fmt: skip
    assert 'hit cap' in cg.table_markdown([rec])


def test_provenance_names_the_code_and_the_time(monkeypatch):
    monkeypatch.delenv('FSP_CODE_COMMIT', raising=False)
    p = cg.provenance()
    assert set(p) == {'code_commit', 'finished_at'}
    assert p['code_commit'] and len(p['finished_at']) == 19
    monkeypatch.setenv('FSP_CODE_COMMIT', 'abc1234-frozen')
    assert cg.provenance()['code_commit'] == 'abc1234-frozen'


def test_table_refuses_an_empty_runs_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(cg, 'OUT', tmp_path)
    with pytest.raises(SystemExit, match='no records'):
        cg._cmd_table()
