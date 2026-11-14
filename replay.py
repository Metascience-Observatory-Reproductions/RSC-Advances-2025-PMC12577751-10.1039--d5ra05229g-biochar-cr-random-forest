"""Regenerate the simulated-looking rows of the supplementary file RA-015-D5RA05229G-s001.csv
(RSC Advances 2025, doi 10.1039/d5ra05229g) with NumPy only.

One program, one seed, drawn in order:

    rng = np.random.default_rng(2026)
    pH               = rng.uniform(2, 8, 600)
    ionic_strength_M = rng.choice([0, 0.01, 0.05, 0.1], 600, p=[.35, .25, .25, .15])
    C0_mgL           = rng.uniform(10, 100, 600)
    dosage_gL        = rng.uniform(0.5, 2, 600)
    time_min         = rng.uniform(5, 240, 600)
    rng.standard_normal(600)         # 600 normal draws consumed here (noise for Qe_mgg; Qe_mgg itself is not reproduced)
    split            = where(rng.random(600) < 0.7, 'train_dev', 'external_test')
    removal_pct      = clip(Qe_mgg * dosage_gL / C0_mgL * 100, 0, 100)   # from the published Qe

The file's first four rows carry the names of Excel files and are not from the stream; the
following 600 rows (replicate_id synth_0 .. synth_599) are compared with the generator.
Writes compare.csv; exits non-zero unless every claimed cell is reproduced (the five generated columns
bit for bit; the derived removal_pct to a relative 1e-12).
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, N, SKIP = 2026, 600, 4          # the generated rows are file rows 4..603 (0-based)
DERIVED_REL_TOL = 1e-12               # removal_pct is computed from the published Qe; floating-point order differs

with open(HERE / (HERE.name + '.csv'), newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
pub_rows = rows[SKIP:SKIP + N]
assert len(pub_rows) == N and all(r['replicate_id'] == f'synth_{i}' for i, r in enumerate(pub_rows))

rng = np.random.default_rng(SEED)
gen = {}
gen['pH'] = rng.uniform(2, 8, N)                                                  # draws 0-599
gen['ionic_strength_M'] = rng.choice([0.0, 0.01, 0.05, 0.1], N, p=[.35, .25, .25, .15])  # draws 600-1199
gen['C0_mgL'] = rng.uniform(10, 100, N)                                           # draws 1200-1799
gen['dosage_gL'] = rng.uniform(0.5, 2, N)                                         # draws 1800-2399
gen['time_min'] = rng.uniform(5, 240, N)                                          # draws 2400-2999
qe = np.array([float(r['Qe_mgg']) for r in pub_rows])
gen['removal_pct'] = np.clip(qe * gen['dosage_gL'] / gen['C0_mgL'] * 100, 0, 100)  # derived (uses published Qe)

rng.standard_normal(600)                                                          # 600 normal draws (noise for Qe_mgg)
gen['split'] = np.where(rng.random(N) < 0.7, 'train_dev', 'external_test')        # 70 % development / 30 % external test

order = ['time_min', 'pH', 'ionic_strength_M', 'C0_mgL', 'dosage_gL', 'removal_pct']
out, tally = [], {c: [0, 0, 0] for c in order + ['split']}   # reproduced, bit-identical, n
for i, r in enumerate(pub_rows):
    o = {'file_row': SKIP + i + 2, 'replicate_id': r['replicate_id']}   # file_row: line number in the CSV, header = 1
    for c in order:
        p, g = float(r[c]), float(gen[c][i])
        d = p - g
        t = tally[c]
        t[2] += 1
        t[1] += d == 0
        t[0] += (d == 0) if c != 'removal_pct' else abs(d) <= DERIVED_REL_TOL * abs(p)
        o[f'{c}_published'], o[f'{c}_generated'] = repr(p), repr(g)
        o[f'{c}_diff'] = '0' if d == 0 else f'{d:.2e}'
    sp, sg = r['split'], str(gen['split'][i])
    tally['split'][2] += 1
    tally['split'][1] += sp == sg
    tally['split'][0] += sp == sg
    o['split_published'], o['split_generated'], o['split_diff'] = sp, sg, ''
    out.append(o)
with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

ok = n = 0
for c in order + ['split']:
    r_, b_, n_ = tally[c]
    print(f'{c}: {r_} of {n_} reproduced ({b_} bit-identical)' + ('' if c != 'removal_pct' else f'; the rest within relative {DERIVED_REL_TOL:g}') + ('; text compared' if c == 'split' else ''))
    ok += r_
    n += n_
print(f'\n{ok} of {n} claimed cells reproduced.')
sys.exit(0 if ok == n else 1)
