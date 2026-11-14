"""Consistency checks on RA-015-D5RA05229G-s001.csv that need no generator, plus two
one exploratory check on the column that is not reproduced (Qe_mgg).
Optional: scikit-learn (checks 6-7 are skipped without it)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / (HERE.name + '.csv'))
first, syn = df.iloc[:4], df.iloc[4:].reset_index(drop=True)
t, pH, I, C0, D, Q, R = (syn[c].to_numpy() for c in
                         ['time_min', 'pH', 'ionic_strength_M', 'C0_mgL', 'dosage_gL', 'Qe_mgg', 'removal_pct'])

print('1. Row labels')
print(f'   rows in file: {len(df)}; rows with replicate_id "synth_<i>": {syn.replicate_id.str.fullmatch(r"synth_\d+").sum()}')
print(f'   first four rows: replicate_id = {first.replicate_id.tolist()}')
print(f'   condition_id of the 600 synth rows = "synth_cond_(i mod 40)": '
      f'{(syn.condition_id == "synth_cond_" + (np.arange(600) % 40).astype(str)).all()}; distinct values {syn.condition_id.nunique()}')
print(f'   split: {syn.split.value_counts().to_dict()} ({(syn.split == "train_dev").mean():.3f} train_dev)')
print('   first four rows (time_min, pH, Qe_mgg): ' + '; '.join(
    f'{a:g}, {b:g}, {c:.4f}' for a, b, c in zip(first.time_min, first.pH, first.Qe_mgg)))

print('2. Constant columns and ranges, against what the paper states (Methods 2.4 Batch adsorption)')
print(f'   temperature_C: {sorted(set(syn.temperature_C))} (paper: 307 K = {307 - 273.15:.2f} C); '
      f'stirring_rpm: {sorted(set(syn.stirring_rpm))} (paper: 250 rpm)')
for name, arr, paper in [('pH', pH, 'pH 2.0-11.0'), ('time_min', t, 'contact time 5-330 min'),
                         ('C0_mgL', C0, 'initial Cr(VI) 20-140 mg/L'),
                         ('ionic_strength_M', I, 'KCl 0.05-0.40 M'),
                         ('dosage_gL', D, 'adsorbent 0.05-0.125 g (0.10 g in 50 mL = 2 g/L)')]:
    print(f'   {name}: file {arr.min():.4g} to {arr.max():.4g}; paper: {paper}')
print(f'   ionic_strength_M values: {sorted(set(I))}; counts {[int((I == v).sum()) for v in sorted(set(I))]}')

print('3. removal_pct = min(100, Qe_mgg * dosage_gL / C0_mgL * 100)')
raw = Q * D / C0 * 100
print(f'   max |removal_pct - formula| = {np.abs(np.minimum(raw, 100) - R).max():.2e}; '
      f'rows where the formula exceeds 100 (shown as 100): {(raw > 100).sum()} of 600; rows below 100: {(R < 100).sum()}')

print('4. Mass balance: Qe = (C0 - Ce) V / m = (C0 - Ce) / dosage, so Qe * dosage / C0 cannot exceed 1')
print(f'   rows with Qe*dosage/C0 > 1: {(Q * D / C0 > 1).sum()} of 600 (largest ratio {(Q * D / C0).max():.2f})')
print(f'   Qe_mgg range {Q.min():.2f} to {Q.max():.2f}; paper Table 1 Qe parameters: 28.01-32.13 mg/g')

print('5. Article text (needs sources/ copy of the article XML)')
xml = HERE / 'sources' / '10.1039--d5ra05229g.xml'
if xml.exists():
    txt = re.sub(r'<[^>]+>', ' ', xml.read_text(encoding='utf-8'))
    for w in [r'synth_', r'\bsynthetic', r'simulat', r'\bseeds?\b', r'\bgenerated\b']:
        hits = [txt[max(0, m.start() - 40):m.end() + 40].replace('\n', ' ') for m in re.finditer(w, txt, flags=re.I)]
        print(f'   {w}: {len(hits)}' + ''.join(f'\n      ...{h}...' for h in hits))
    print('   unfilled placeholders:', sorted(set(m.group(0) for m in re.finditer(r'\[\s*[NK]\s*\w*\s*\]', txt))))
else:
    print('   skipped (no sources/ copy)')

# exploratory checks on Qe_mgg and split ------------------------------------------------
X = np.c_[t, pH, I, C0, D]
try:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.model_selection import cross_val_predict
except ImportError:
    GradientBoostingRegressor = None

print('6. Qe_mgg against the normal draws that follow the five uniform blocks (exploratory)')
if GradientBoostingRegressor is None:
    print('   skipped (scikit-learn not installed)')
else:
    rng = np.random.default_rng(2026)
    rng.random(3000)                      # pH, choice, C0, dosage, time
    z = rng.standard_normal(3000)
    res = Q - cross_val_predict(GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                                                          random_state=0), X, Q, cv=5)
    cs = np.array([np.corrcoef(z[a:a + 600], res)[0, 1] for a in range(2401)])
    print(f'   residual of a smooth fit (sd {res.std():.2f}) vs standard_normal(600) drawn straight after the uniforms: '
          f'r = {cs[0]:.2f}; over the 2400 other offsets of that stream |r| <= {np.abs(cs[1:]).max():.2f}')
    print('   (Qe_mgg is therefore a smooth function of the inputs plus noise that looks drawn from the same stream; '
          'the function itself was not recovered)')

print('7. Random forest with the paper\'s stated hyperparameters on these 600 rows (exploratory)')
if GradientBoostingRegressor is None:
    print('   skipped (scikit-learn not installed)')
else:
    perm = np.random.default_rng(2025).permutation(600)
    tr, te = perm[:420], perm[420:]
    rf = RandomForestRegressor(n_estimators=600, min_samples_split=4, min_samples_leaf=2, max_features='sqrt',
                               random_state=2025, n_jobs=1).fit(X[tr], Q[tr])
    p = rf.predict(X[te])
    rmse = np.sqrt(np.mean((Q[te] - p) ** 2))
    r2 = 1 - np.sum((Q[te] - p) ** 2) / np.sum((Q[te] - Q[te].mean()) ** 2)
    print(f'   70/30 split (seed 2025): test RMSE {rmse:.2f} mg/g, R2 {r2:.3f}; paper Table 2: RMSE 0.454, R2 0.994')
print('   SI Table S7 (RFR on the external test set): R2 0.933553, RMSE 1.327498 mg/g; main-text Table 2 and Results: R2 0.994, RMSE 0.454')

print('8. The four rows that are not from the stream, against SI Table S4 (ANOVA for contact time; means of 3 replicates)')
print('   SI Table S4 average Qe: 5 min 17.06667, 10 min 14.00533 mg/g')
print('   file rows 0-3 Qe_mgg: ' + ', '.join(f'{v:.5f}' for v in first.Qe_mgg)
      + f'; rows 0-3 have time_min == pH: {(first.time_min == first.pH).all()}, removal_pct = Qe*dosage/C0*100: '
      + str(np.allclose(first.Qe_mgg * first.dosage_gL / first.C0_mgL * 100, first.removal_pct)))

print('9. Does split separate on a threshold of a 600-draw block of the uniform stream after position 3000?')
u = np.random.default_rng(2026).random(8000)
sp = (syn.split == 'train_dev').to_numpy()
hits = [a for a in range(3000, 8000 - 599) if u[a:a + 600][sp].max() < u[a:a + 600][~sp].min()
        or u[a:a + 600][~sp].max() < u[a:a + 600][sp].min()]
print(f'   block starts that separate the two labels exactly: {hits if hits else "none"} (of {8000 - 599 - 3000} tried)')
