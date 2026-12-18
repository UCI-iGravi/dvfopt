"""2D comparison driver: FSP vs the windowed engine vs Garanzha et al. 2021 (two conventions).

Research script, NOT part of the dvfopt package. Run from the repo root (paths resolve from
the working directory):

    python .../compare_garanzha_2d.py --select
    python .../compare_garanzha_2d.py --run METHOD CASE
    python .../compare_garanzha_2d.py --table
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path('benchmarks').resolve()))
import canonical_2d as c2
import garanzha2d
from fsp_local import fsp_local

CAP_S = 3600
METHODS = ('fsp', 'engine', 'garanzha', 'garanzha_unit')
SOURCES = ('origins', 'synthetic', 'crops')
OUT = Path('benchmarks/output/feasible_side_2d')
FOLDED = c2.THRESHOLD - c2.ERR_TOL  # one gauge for "folded" everywhere


def _cells(phi2):
    from dvfopt.constraints import SimplexConstraint2DBilinear
    from dvfopt.core.windowed import min_field

    H, W = phi2.shape[1:]
    return np.asarray(min_field(SimplexConstraint2DBilinear(shape=(H, W)), phi2))[:-1, :-1]


def eligible(phi2):
    """Some cell is folded and none on the outer cell ring is."""
    bad = _cells(phi2) < FOLDED
    ring = np.zeros_like(bad)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    return bool(bad.any() and not (bad & ring).any())


def _phi2(field):
    return np.asarray(field)[1:, 0]


def _loaded():
    for src in SOURCES:
        for case in c2.cases(src):
            yield case, _phi2(c2.load_case(case))


def select():
    return [case.id for case, phi2 in _loaded() if eligible(phi2)]


def extras(phi_in2, phi_out2):
    H, W = phi_in2.shape[1:]
    diff = phi_out2 - phi_in2
    ring = np.ones((H, W), bool)
    ring[1:-1, 1:-1] = False
    ring_max = float(np.abs(diff[:, ring]).max())
    num = float(np.linalg.norm(diff))
    den = float(np.linalg.norm(phi_in2 - phi_in2.mean(axis=(1, 2), keepdims=True)))
    rel = 0.0 if num == 0 else (float('inf') if den == 0 else num / den)
    new = int(((_cells(phi_in2) >= FOLDED) & (_cells(phi_out2) < FOLDED)).sum())
    U, _ = garanzha2d.pack(phi_out2, 'index')
    if garanzha2d.min_det(U, (H, W)) <= 0:
        dist = float('inf')
    else:
        dist = float(garanzha2d.energy(U, (H, W), eps=0.0, locked=False)[0]) / (
            4 * (H - 1) * (W - 1)
        )
    return {'ring_max_move': ring_max, 'rel_move': rel, 'new_folds': new, 'distortion_mean': dist}


def _jsonable(d):
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in d.items()}


def provenance():
    """Which code produced a record and when: FSP_CODE_COMMIT if set (a frozen copy), else git here."""
    commit = os.environ.get('FSP_CODE_COMMIT') or 'unknown'
    if not os.environ.get('FSP_CODE_COMMIT'):
        here = Path(__file__).resolve().parent

        def git(*a):
            return subprocess.run(
                ['git', *a], cwd=here, capture_output=True, text=True, check=True, timeout=30
            ).stdout.strip()

        try:
            commit = git('rev-parse', '--short', 'HEAD')
            if git('status', '--porcelain', '--', '.'):
                commit += '-dirty'
        except (OSError, subprocess.SubprocessError):
            commit = 'unknown'
    return {'code_commit': commit, 'finished_at': datetime.now().isoformat(timespec='seconds')}


def run(method, case_id):
    if method not in METHODS:
        sys.exit(f'unknown method {method!r}; choose from {METHODS}')
    case = next((c for src in SOURCES for c in c2.cases(src) if c.id == case_id), None)
    if case is None:
        sys.exit(f'unknown case {case_id!r}; list them with --select')
    if method == 'engine':
        from dvfopt import correct_dvf  # import outside the timed region
    phi = c2.load_case(case)
    phi2 = _phi2(phi)
    own = {}
    t0 = time.perf_counter()
    if method == 'fsp':
        out2 = fsp_local(phi2, budget=CAP_S, log=None)
    elif method == 'engine':
        res = correct_dvf(
            phi,
            constraint='bilinear',
            strategy='isqp_windowed',
            objective='l2',
            time_budget_s=CAP_S,
        )
        out2 = _phi2(res.corrected)
    elif method in ('garanzha', 'garanzha_unit'):
        out2, g = garanzha2d.untangle_vec(
            phi2, 'listing' if method == 'garanzha' else 'index', CAP_S
        )
        own = {
            'funcalls_total': int(sum(g['funcalls'])),
            'outers_done': int(g['outers_done']),
            'mindet': float(g['mindet']),
            'hit_cap': bool(g['hit_cap']),
            'own_success': bool(g['own_success']),
        }
    else:
        raise ValueError(f'unknown method {method!r}')
    wall = time.perf_counter() - t0
    out = c2.as_field(out2)
    m = c2.metrics(phi, out, elapsed=wall)
    rec = dict(m)
    rec.update(extras(phi2, out2))
    rec.update(case=case_id, method=method, shape=f'{phi2.shape[1]}x{phi2.shape[2]}', wall_s=wall)
    if not own:
        own = {'hit_cap': wall >= CAP_S, 'own_success': bool(m['certified'])}
    rec.update(own)
    rec.update(provenance())
    rec = _jsonable(rec)
    d = OUT / 'runs'
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{case_id}__{method}.json').write_text(json.dumps(rec, indent=1))
    np.save(d / f'{case_id}__{method}.npy', out2)
    return rec


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return str(x)
    return f'{x:.4g}'


COLS = (
    ('case', 'case'), ('method', 'method'), ('shape', 'shape'), ('bilinear_n_below_init', 'below0'),
    ('bilinear_n_below_final', 'below'), ('bilinear_n_neg_final', 'neg'), ('bilinear_min_final', 'min'),
    ('certified', 'cert'), ('l2_move', 'l2'), ('rel_move', 'rel'), ('ring_max_move', 'ring'),
    ('distortion_mean', 'distort'), ('new_folds', 'newfolds'), ('moved_frac_0p5px', 'moved'),
    ('move_p95_px', 'p95'), ('wall_s', 'wall_s'),
)  # fmt: skip


def table_markdown(records, order=None):
    order = list(order or [])
    recs = sorted(
        records,
        key=lambda r: (
            order.index(r['case']) if r['case'] in order else len(order),
            r['case'],
            METHODS.index(r['method']) if r['method'] in METHODS else len(METHODS),
        ),
    )
    lines = ['| ' + ' | '.join(h for _, h in COLS) + ' | note |', '|' + '---|' * (len(COLS) + 1)]
    for r in recs:
        cells = [_num(r.get(k, '')) for k, _ in COLS]
        lines.append(
            '| ' + ' | '.join(cells) + ' | ' + ('hit cap' if r.get('hit_cap') else '') + ' |'
        )
    lines.append('')
    for m in METHODS:
        rs = [r for r in records if r['method'] == m]
        if not rs:
            continue
        lines.append(
            f'{m}: {len(rs)} cases, certified at 0.01: {sum(bool(r.get("certified")) for r in rs)}, '
            f'certified at 0: {sum(r.get("bilinear_n_neg_final", 1) == 0 for r in rs)}, '
            f'capped: {sum(bool(r.get("hit_cap")) for r in rs)}, '
            f'median wall: {np.median([r["wall_s"] for r in rs]):.1f} s'
        )
    return '\n'.join(lines)


def _cmd_select():
    ids, skipped = [], 0
    for case, phi2 in _loaded():
        if eligible(phi2):
            ids.append(case.id)
            print(
                f'{case.id}  {phi2.shape[1]}x{phi2.shape[2]}  below0.01={int((_cells(phi2) < FOLDED).sum())}'
            )
        elif (_cells(phi2) < FOLDED).any():
            skipped += 1
    print(f'{len(ids)} eligible; {skipped} folded cases not eligible')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'select.json').write_text(json.dumps(ids))


def _cmd_table():
    recs = [json.loads(p.read_text()) for p in sorted((OUT / 'runs').glob('*.json'))]
    if not recs:
        sys.exit(f'no records under {OUT / "runs"}; run --run first')
    sel = OUT / 'select.json'
    text = table_markdown(recs, json.loads(sel.read_text()) if sel.exists() else None)
    print(text)
    (OUT / 'table.md').write_text(text + '\n')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['--select']:
        _cmd_select()
    elif a[:1] == ['--run'] and len(a) == 3:
        r = run(a[1], a[2])
        print(
            {k: r[k] for k in ('case', 'method', 'certified', 'bilinear_n_below_final', 'wall_s')}
        )
    elif a[:1] == ['--table']:
        _cmd_table()
    else:
        sys.exit('usage: --select | --run METHOD CASE | --table')
