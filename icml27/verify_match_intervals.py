"""Independent reconstruction of paired episode-bootstrap audit intervals."""
import csv
import math
import sys
from collections import defaultdict
import numpy as np

def rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

def percentile(values, p):
    values = sorted(values)
    x = p * (len(values) - 1)
    i = math.floor(x)
    j = math.ceil(x)
    return values[i] + (x - i) * (values[j] - values[i])

audits = rows(sys.argv[1])
by_source = defaultdict(list)
for row in audits:
    by_source[row['source']].append(row)
max_error = 0.0
count = 0
for source, summaries in by_source.items():
    raw = rows(source)
    groups = defaultdict(list)
    keys = set()
    for row in raw:
        key = (int(row['episode']), row['kind'], int(row['draw']))
        if key in keys:
            raise ValueError(f'duplicate {source}: {key}')
        keys.add(key)
        groups[key[:2]].append(row)
    episodes = sorted({k[0] for k in keys})
    expected = {(e, k, d) for e in episodes for k in ('error', 'true', 'random', 'force_centroid') for d in (range(8) if k == 'random' else [-1])}
    if not episodes or keys != expected or len(summaries) != 6:
        raise ValueError(f'incomplete grid or audit: {source}')
    ix = np.random.default_rng(20261223).integers(0, len(episodes), (2000, len(episodes)))
    for summary in summaries:
        metric = summary['metric']
        comparator = summary['comparison'].removeprefix('error-minus-')
        if metric not in ('match_credit', 'match_regret') or comparator not in ('true', 'random', 'force_centroid'):
            raise ValueError(f'unexpected summary: {summary}')
        def avg(e, kind):
            vals = [float(r[metric]) for r in groups[(e, kind)]]
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f'nonfinite value: {source}')
            return sum(vals) / len(vals)
        delta = np.array([avg(e, 'error') - avg(e, comparator) for e in episodes])
        boot = [sum(delta[i] for i in sample) / len(episodes) for sample in ix]
        actual = (sum(delta) / len(delta), percentile(boot, 0.025), percentile(boot, 0.975))
        stored = tuple(float(summary[k]) for k in ('mean', 'lo', 'hi'))
        if int(summary['n']) != len(episodes) or not all(math.isfinite(v) for v in stored):
            raise ValueError(f'invalid audit row: {summary}')
        err = max(abs(a - b) for a, b in zip(actual, stored))
        max_error = max(max_error, err)
        if err > 1e-10:
            raise AssertionError(f'{source} {metric} {comparator}: {actual} != {stored}')
        count += 1
print(f'checked {count} rows from {len(by_source)} files; max absolute difference {max_error:.3g}')
