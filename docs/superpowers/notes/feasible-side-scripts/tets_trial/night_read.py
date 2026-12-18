"""Reading the whole-volume runs of the night of 2026-12-10 from their logs (logs and JSON only).

Nothing here opens a field. The numbers of section 9 of
docs/superpowers/specs/2026-12-10-fsp-3d-all-tests-design.md come from these four commands:

  python night_read.py slabs REF/run.log NEW/run.log
      the slab lines of two runs side by side, level by level
  python night_read.py parts REF/full_reading.json NEW/full_reading.json [...]
      the reader's figures side by side: whole volume, planes 24 to 503, single bands
  python night_read.py steps LOAD.csv NAME=RUN.log=YYYY-mm-ddTHH:MM:SS [...]
      seconds a Newton step by level, beside the machine's CPU in the same minutes
      (LOAD.csv: typeperf, total CPU and free memory; the time is the clock time of t=0)
  python night_read.py busy NAME=RUN.log [...]
      how many slabs run at once: a replay of the pool from the slab walls
  python night_read.py check
      the self-check of the replay
"""

import csv
import datetime as dt
import heapq
import json
import math
import re
import statistics
import sys

SLAB = re.compile(
    # a slab solved without the multigrid prints no "mg" field
    r't=\s*([\d.]+)s mu=(\S+) slab z\[(\d+),(\d+)\): newton (\d+) cg (\d+)(?: mg (\d+))? '
    r'L2=\s*([\d.]+) wall (\d+)s ended: (\S+)'
)
DONE = re.compile(r'level (\S+) DONE t=(\d+)s')


def read_slabs(path):
    """{mu text: [slab dict, ...]} in the log's order, and [(level name, t of its DONE line)]."""
    slabs, done = {}, []
    with open(path, errors='replace') as f:
        lines = f.readlines()
    for line in lines:
        m = SLAB.search(line)
        if m:
            t, mu, a, b, nw, cg, mg, l2, wall, end = m.groups()
            row = dict(
                t=float(t), a=int(a), b=int(b), nw=int(nw), lin=int(cg) + int(mg or 0), l2=float(l2)
            )
            row.update(wall=int(wall), end=end.rstrip(','))
            slabs.setdefault(mu, []).append(row)
            continue
        d = DONE.search(line)
        if d:
            done.append((d.group(1), int(d.group(2))))
    return slabs, done


def cmd_slabs(ref, new):
    sa, _ = read_slabs(ref)
    sb, _ = read_slabs(new)
    last_mu = list(sa)[-1]
    for mu in sa:
        ka = {(r['a'], r['b']): r for r in sa[mu]}
        kb = {(r['a'], r['b']): r for r in sb.get(mu, [])}
        print('mu', mu, 'slabs', len(ka), len(kb), 'same partition', sorted(ka) == sorted(kb))
        ssa = ssb = ra = rb = 0.0
        wa = wb = na = nb = ca = cb = 0
        z_end = max(k[1] for k in ka)
        for k in sorted(ka):
            a, b = ka[k], kb.get(k)
            if b is None:
                print('  missing', k)
                continue
            first, last = k[0] == 0, k[1] == z_end
            if mu == last_mu or first or last or 'cap' in (a['end'], b['end']):
                tag = ' FIRST' if first else (' LAST' if last else '')
                print(
                    '  z[%3d,%3d) L2 %9.3f -> %9.3f (x%.3f) newton %2d -> %2d wall %4d -> %4d s  %s -> %s%s'
                    % (
                        k[0],
                        k[1],
                        a['l2'],
                        b['l2'],
                        b['l2'] / a['l2'],
                        a['nw'],
                        b['nw'],
                        a['wall'],
                        b['wall'],
                        a['end'],
                        b['end'],
                        tag,
                    )
                )
            ssa += a['l2'] ** 2
            ssb += b['l2'] ** 2
            if not first:
                ra += a['l2'] ** 2
                rb += b['l2'] ** 2
            wa += a['wall']
            wb += b['wall']
            na += a['nw']
            nb += b['nw']
            ca += a['end'] == 'cap'
            cb += b['end'] == 'cap'
        print(
            '  all slabs: L2 %.1f -> %.1f (x%.3f); without the first slab: %.1f -> %.1f (x%.3f); '
            'slab walls %d -> %d s (x%.2f); newton %d -> %d; at the cap %d -> %d'
            % (
                math.sqrt(ssa),
                math.sqrt(ssb),
                math.sqrt(ssb / ssa),
                math.sqrt(ra),
                math.sqrt(rb),
                math.sqrt(rb / ra),
                wa,
                wb,
                wb / wa,
                na,
                nb,
                ca,
                cb,
            )
        )


def cmd_parts(paths):
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f)['FSP, no pins'])
    names = [p.replace('\\', '/').split('/')[-2] for p in paths]
    print(names)

    def table(label, parts):
        print(label)
        for k in parts[0]:
            vals = [p.get(k) for p in parts]
            if not all(isinstance(v, (int, float)) for v in vals):
                print('   %-16s' % k, vals)
                continue
            ratio = ''
            if vals[0]:
                ratio = '   x' + ' x'.join('%.4f' % (v / vals[0]) for v in vals[1:])
            print('   %-16s' % k, '  '.join('%14.6g' % v for v in vals), ratio)

    table('whole', [r['whole'] for r in runs])
    table('without_edge_bands', [r['without_edge_bands'] for r in runs])
    n_bands = len(runs[0]['bands'])
    for i in (0, 1, n_bands - 1):
        table('band %d' % i, [r['bands'][i] for r in runs])
    for nm, r in zip(names, runs):
        b = r['bands']
        mid = math.sqrt(sum(x['ss'] for x in b[2 : n_bands - 2]))
        print(
            '%s: L2 of band 0 %.1f, band 1 %.1f, bands 2..%d together %.1f, the last band %.1f'
            % (
                nm,
                math.sqrt(b[0]['ss']),
                math.sqrt(b[1]['ss']),
                n_bands - 3,
                mid,
                math.sqrt(b[-1]['ss']),
            )
        )
    for nm, r in zip(names[1:], runs[1:]):
        ratios = [math.sqrt(b1['ss'] / b0['ss']) for b0, b1 in zip(runs[0]['bands'], r['bands'])]
        print('per-band L2, %s over %s:' % (nm, names[0]), ' '.join('%.3f' % v for v in ratios))


def read_load(path):
    """[(time, total CPU %, free MB)] of a typeperf CSV; the free memory is the last column."""
    out = []
    with open(path, newline='') as f:
        rows = csv.reader(f)
        next(rows)
        for row in rows:
            try:
                t = dt.datetime.strptime(row[0].split('.')[0], '%m/%d/%Y %H:%M:%S')
                out.append((t, float(row[1]), float(row[-1])))
            except (ValueError, IndexError):
                pass
    return out


def cmd_steps(load_csv, specs):
    load = read_load(load_csv)

    def cpu(a, b):
        s = [c for t, c, _ in load if a <= t <= b]
        return sum(s) / len(s) if s else float('nan')

    for spec in specs:
        name, path, t0s = spec.split('=')
        t0 = dt.datetime.strptime(t0s, '%Y-%m-%dT%H:%M:%S')
        slabs, _ = read_slabs(path)
        print('==', name, path)
        for mu, rows in slabs.items():
            per = [r['wall'] / r['nw'] for r in rows if r['end'] == 'retired' and r['nw']] or [
                float('nan')
            ]
            walls = sum(r['wall'] for r in rows)
            nw = max(sum(r['nw'] for r in rows), 1)
            first = t0 + dt.timedelta(seconds=min(r['t'] - r['wall'] for r in rows))
            last = t0 + dt.timedelta(seconds=max(r['t'] for r in rows))
            head = (mu, first.strftime('%H:%M'), last.strftime('%H:%M'), len(rows), walls, nw)
            cost = (
                sum(r['lin'] for r in rows) / nw,
                walls / nw,
                statistics.median(per),
                min(per),
                max(per),
            )
            print(
                '  mu %-7s %s..%s  slabs %2d  walls %6d s  newton %4d  linear iterations a step %5.2f  '
                's a step: all %5.2f, the slabs that retired: median %5.2f (min %5.2f, max %5.2f)  machine CPU %4.1f %%'
                % (head + cost + (cpu(first, last),))
            )


def replay(walls, workers=4):
    """Workers take the walls in order; returns (makespan, [seconds with k of them busy])."""
    free = [0.0] * workers
    spans = []
    for w in walls:
        s = heapq.heappop(free)
        spans.append((s, s + w))
        heapq.heappush(free, s + w)
    busy = [0.0] * (workers + 1)
    n, last = 0, 0.0
    for t, d in sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans]):
        busy[n] += t - last
        n, last = n + d, t
    return (max(e for _, e in spans) if spans else 0.0), busy


def cmd_busy(specs):
    """A level is two rounds (the slabs of even index, then of odd index), four workers a round."""
    for spec in specs:
        name, path = spec.split('=')
        slabs, done = read_slabs(path)
        print('==', name)
        tot = [0.0] * 5
        prev = done[0][1]
        for (lev, tend), rows in zip(done[1:], slabs.values()):
            walls = [r['wall'] for r in sorted(rows, key=lambda r: r['a'])]
            e0, b0 = replay(walls[0::2])
            e1, b1 = replay(walls[1::2])
            busy = [x + y for x, y in zip(b0, b1)]
            sim = e0 + e1
            two = sorted(walls)[-2:]
            print(
                '  level %-7s measured %5d s, replayed %5.0f s | one slab alone %5.0f s (%4.1f %%), two %4.0f, three %4.0f, '
                'four %5.0f s (%4.1f %%) | the two longest slabs %d + %d = %d s'
                % (
                    lev,
                    tend - prev,
                    sim,
                    busy[1],
                    100 * busy[1] / sim,
                    busy[2],
                    busy[3],
                    busy[4],
                    100 * busy[4] / sim,
                    two[1],
                    two[0],
                    sum(two),
                )
            )
            tot = [x + y for x, y in zip(tot, busy)]
            prev = tend
        s = sum(tot)
        print(
            '  all levels, replayed %5.0f s: one slab alone %4.1f %%, two %4.1f %%, three %4.1f %%, four %4.1f %%'
            % (s, *(100 * x / s for x in tot[1:]))
        )


def check():
    end, busy = replay([4, 1, 1, 1, 1], workers=2)
    assert end == 4 and busy == [0.0, 0.0, 4.0], (end, busy)
    end, busy = replay([6, 1, 1], workers=4)
    assert end == 6 and busy == [0.0, 5.0, 0.0, 1.0, 0.0], (end, busy)
    print('self-check ok')


if __name__ == '__main__':
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ''), sys.argv[2:]
    if cmd == 'slabs' and len(args) == 2:
        cmd_slabs(*args)
    elif cmd == 'parts' and len(args) >= 2:
        cmd_parts(args)
    elif cmd == 'steps' and len(args) >= 2:
        cmd_steps(args[0], args[1:])
    elif cmd == 'busy' and args:
        cmd_busy(args)
    elif cmd == 'check':
        check()
    else:
        sys.exit(__doc__)
