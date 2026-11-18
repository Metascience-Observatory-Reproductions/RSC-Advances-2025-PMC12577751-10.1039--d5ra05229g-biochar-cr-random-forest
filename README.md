# Reproducing data in "Integrating artificial intelligence with kinetic studies for Cr(vi) removal using young durian fruit biochar: a random forest regressor approach" with a random number generator

**Summary**

- In the supplementary spreadsheet `RA-015-D5RA05229G-s001.csv`, 600 of its 604 rows (`replicate_id` `synth_0` to `synth_599`) have the columns `pH`, `ionic_strength_M`, `C0_mgL`, `dosage_gL` and `time_min` equal, bit for bit, to the output of one seeded NumPy generator (`np.random.default_rng(2026)`), drawn in that order. That is 3,000 cells.
- The 600 `split` labels (`train_dev` / `external_test`) are reproduced by the next draws in the same stream, and `removal_pct` equals `min(100, Qe × dosage / C0 × 100)` computed from the generated inputs and the published `Qe_mgg` (1,200 more cells; 4,200 in all).
- The paper describes its data as experimental: "trained on a limited set of experimental data" (Introduction), and the data availability statement calls the supplementary data "experimental results". It does not say any rows were generated. The only marker is the label `synth_` inside the CSV.
- The 600 rows have constant temperature (25 °C) and stirring (200 rpm) and input ranges that differ from the Methods (for example KCl 0–0.10 M against "0.05–0.40 M"). 395 of the 600 rows have `Qe_mgg × dosage_gL / C0_mgL` above 1, which a mass balance (Qe = (C0 − Ce)·V/m, dosage = m/V) does not allow.
- `Qe_mgg` is not reproduced: it is a smooth function of the inputs plus noise, and that noise correlates with normal draws that sit in the same stream.

## Paper

Duy-Khoi Nguyen, Quang-Thanh Nguyen, Van-Phuc Dinh. "Integrating artificial intelligence with kinetic studies for Cr(vi) removal using young durian fruit biochar: a random forest regressor approach". *RSC Advances* 2025, 15(49), 42238–42253. DOI: [10.1039/d5ra05229g](https://doi.org/10.1039/d5ra05229g). Europe PMC: [PMC12577751](https://europepmc.org/article/PMC/PMC12577751).

## Dataset

The file is the first supplementary file, `RA-015-D5RA05229G-s001.csv` (604 rows, 12 columns; copied here as the `.csv` of this repository). The paper's text describes the study as using "a Random Forest Regressor (RFR) trained on a limited set of experimental data" (Introduction). Methods 2.4 (Batch adsorption) lists the ranges studied: "solution pH (2.0–11.0), contact time (5–330 minutes), initial Cr(vi) concentration (20–140 mg L−1), adsorbent dosage (0.05–0.125 g), and ionic strength (KCl concentration: 0.05–0.40 M)", at "307 K" and "250 rpm", and "All experiments were conducted in triplicate". The Data availability statement reads: "The datasets generated and/or analyzed during the current study are available from the corresponding author on reasonable request." and "The data include experimental results on the effects of pH, adsorption time, initial Cr(vi) concentration, material mass, and ionic strength on the adsorption process". The Supplementary Information (`-s002.pdf`) refers to "Dataset S1" as the training data of a random-forest surrogate (Fig. S13).

The file's first four rows are labelled with the names of Excel files (`0_Sheet1_Trung binh.xlsx`, ...); the other 600 rows are labelled `synth_0` ... `synth_599` and `synth_cond_0` ... `synth_cond_39`. The article text does not contain the string `synth_` (`checks.py`, item 5).

## Finding

```python
import numpy as np
rng = np.random.default_rng(2026)
pH               = rng.uniform(2, 8, 600)
ionic_strength_M = rng.choice([0, 0.01, 0.05, 0.1], 600, p=[.35, .25, .25, .15])
C0_mgL           = rng.uniform(10, 100, 600)
dosage_gL        = rng.uniform(0.5, 2, 600)
time_min         = rng.uniform(5, 240, 600)
noise            = rng.standard_normal(600)          # drawn, not used in any reproduced column
split            = np.where(rng.random(600) < 0.7, 'train_dev', 'external_test')
removal_pct      = np.clip(Qe_mgg * dosage_gL / C0_mgL * 100, 0, 100)   # Qe_mgg taken from the file
```

- **Ranges.** pH 2–8, KCl 0 / 0.01 / 0.05 / 0.10 M (35 / 25 / 25 / 15 % of rows), initial concentration 10–100 mg/L, dosage 0.5–2 g/L, time 5–240 min. Every `time_min`, `pH`, `C0_mgL`, `dosage_gL` and `ionic_strength_M` value equals the generator's output exactly (600 of 600 each); the file prints full double precision.
- **One program.** The blocks sit at consecutive stream positions 0–2999 (pH, ionic strength, concentration, dosage, time), so one program drew them in this order.
- **Derived and following draws.** `removal_pct` is clipped at 100 (395 rows) and is within a relative 1e-12 of the formula (537 of 600 are bit-identical; the rest differ by floating-point rounding). `split` is a per-row draw below 0.7, not the "stratified splitting on initial Cr(vi) concentration" the paper describes.
- **Not described.** The paper does not say that any of these values were simulated.

Run `python replay.py`; it ends with:

```
4200 of 4200 claimed cells reproduced.
```

## Published vs generated values

Values rounded for display (`compare.csv` has the full precision); ionic strength in M.

<table>
<tr><th rowspan="2">replicate_id</th><th colspan="2">time_min</th><th colspan="2">pH</th><th colspan="2">ionic_strength_M</th><th colspan="2">C0_mgL</th><th colspan="2">dosage_gL</th><th colspan="2">removal_pct</th><th colspan="2">split</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>synth_0</td><td>136.1157</td><td>136.1157</td><td>3.0736</td><td>3.0736</td><td>0.01</td><td>0.01</td><td>47.7077</td><td>47.7077</td><td>1.5921</td><td>1.5921</td><td>100.0000</td><td>100.0000</td><td>train_dev</td><td>train_dev</td></tr>
<tr><td>synth_1</td><td>228.4331</td><td>228.4331</td><td>5.8395</td><td>5.8395</td><td>0.05</td><td>0.05</td><td>51.3977</td><td>51.3977</td><td>0.7166</td><td>0.7166</td><td>100.0000</td><td>100.0000</td><td>external_test</td><td>external_test</td></tr>
<tr><td>synth_2</td><td>52.8433</td><td>52.8433</td><td>4.8036</td><td>4.8036</td><td>0.01</td><td>0.01</td><td>97.2921</td><td>97.2921</td><td>1.9746</td><td>1.9746</td><td>94.9679</td><td>94.9679</td><td>train_dev</td><td>train_dev</td></tr>
<tr><td colspan="15">... 595 more rows in <code>compare.csv</code> ...</td></tr>
<tr><td>synth_598</td><td>123.5439</td><td>123.5439</td><td>7.5618</td><td>7.5618</td><td>0.00</td><td>0.00</td><td>32.5311</td><td>32.5311</td><td>1.8513</td><td>1.8513</td><td>100.0000</td><td>100.0000</td><td>external_test</td><td>external_test</td></tr>
<tr><td>synth_599</td><td>207.8868</td><td>207.8868</td><td>2.3994</td><td>2.3994</td><td>0.00</td><td>0.00</td><td>86.1155</td><td>86.1155</td><td>1.2085</td><td>1.2085</td><td>100.0000</td><td>100.0000</td><td>train_dev</td><td>train_dev</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Labels.** 600 rows read `synth_<i>`; `condition_id` of these rows is `synth_cond_(i mod 40)`; `split` is 422 `train_dev` and 178 `external_test` (70.3 %).
2. **Constants and ranges.** All 600 rows have `temperature_C` = 25 and `stirring_rpm` = 200; the Methods give 307 K (33.85 °C) and 250 rpm. File ranges: pH 2.01–8.00, time 5.14–239.7 min, C0 10.3–99.95 mg/L, dosage 0.503–2.00 g/L, KCl 0–0.1 M; Methods: pH 2.0–11.0, 5–330 min, 20–140 mg/L, 0.05–0.125 g, 0.05–0.40 M.
3. **removal_pct** equals `min(100, Qe × dosage / C0 × 100)` to within 2.8e-14; 395 rows are at 100, 205 below.
4. **Mass balance.** With Qe = (C0 − Ce)·V/m and dosage = m/V, `Qe × dosage / C0` cannot exceed 1. It does in 395 of 600 rows (largest 5.24). `Qe_mgg` reaches 113.9 mg/g; the paper's Table 1 lists Qe parameters of 28.01–32.13 mg/g.
5. **Article text.** `synth_`: 0 occurrences; `simulat`: 0. The Methods sentence on sample size contains unfilled placeholders: "[Ntotal] independent experiments spanning [Kregimes] operating regimes" and "[Ntrain] development instances and [Ntest] external-test instances".
6. **Qe_mgg and the noise draws** (needs scikit-learn). The residual of a smooth fit of `Qe_mgg` on the five inputs (sd 4.43) correlates r = 0.44 with the 600 normal draws that follow the uniforms; over the 2,400 other offsets of that stream |r| ≤ 0.13.
7. **Random forest on these rows** (needs scikit-learn). With the paper's stated hyperparameters and a 70/30 split (seed 2025): test RMSE 6.55 mg/g, R² 0.930. The main text reports R² 0.994 and RMSE 0.454 (Table 2); SI Table S7 reports R² 0.933553 and RMSE 1.327498.
8. **The four other rows.** Their `Qe_mgg` (17.06667, 14.01133, 14.01133, 17.06667) is close to SI Table S4's means for 5 and 10 min (17.06667, 14.00533); `time_min` equals `pH` in all four (5, 10, 5, 10).

## Not explained

- **`Qe_mgg`** (600 rows): not reproduced. It depends on the inputs and on noise that looks drawn from the same stream (item 6), but the function and noise scale were not recovered.
- **`condition_id`, `replicate_id`, `temperature_C`, `stirring_rpm`:** follow fixed patterns or constants, not stream draws.
- **The first four rows** are not stream values. Item 8 compares them with the SI.
- **Why the file contains these rows**, whether they were used to train or evaluate the model, and what "synth" stands for: the article does not say.
- **Stratification.** The paper says the split is stratified on C0; the labels are reproduced by an unstratified draw.

## Open checks

- Whether the results in the article (Table 2, Figs. S4–S5, S13) were computed from this CSV. Item 7 suggests the reported RMSE is not that of a forest fitted to these 600 rows, but the SI R² (0.9336) is close to it; the underlying data were not available to us.
- Earlier versions of this work (thesis, preprint) were not searched.
- The SI PDF was read only for the passages cited above.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, supplementary spreadsheet, 2026-11-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- `default_rng(2026)` is NumPy's PCG64. `uniform(lo, hi, n)` is `lo + (hi − lo) × random()`; `choice(a, n, p=p)` draws one double per value and maps it with the cumulative probabilities (boundaries 0.35, 0.60, 0.85), so it uses stream positions 600–1199.
- 600 `standard_normal` values consume 612 64-bit words (the ziggurat sampler rejects some), so the `split` draws start at double-stream position 3612. At that position a 600-draw threshold separates the two labels exactly; no other start in 3000–7999 does (`checks.py`, item 9).
- Python is the likely language: the Methods say the forest "is coded in Python and instantiated via scikit-learn".

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'time_min' | `rng = np.random.default_rng(2026)`, then `5 + 235 * rng.random(3000)` | — | 2400–2999 | 600 of 600 |
| F1B2 | , column 'pH' | `rng = np.random.default_rng(2026)`, then `2 + 6 * rng.random(600)` | — | 0–599 | 600 of 600 |
| F1B3 | , column 'C0_mgL' | `rng = np.random.default_rng(2026)`, then `10 + 90 * rng.random(1800)` | — | 1200–1799 | 600 of 600 |
| F1B4 | , column 'dosage_gL' | `rng = np.random.default_rng(2026)`, then `0.5 + 1.5 * rng.random(2400)` | — | 1800–2399 | 600 of 600 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `RSC-Advances-2025-PMC12577751-10.1039--d5ra05229g-biochar-cr-random-forest.csv` | the supplementary file `RA-015-D5RA05229G-s001.csv` as published |
| `replay.py` | regenerates the cells with NumPy only, writes `compare.csv`, exits non-zero on any mismatch |
| `compare.csv` | published, generated and difference for each reproduced cell |
| `checks.py` | consistency checks and exploratory checks (items 1–9) |
| `requirements.txt` | `numpy`, `pandas` (`checks.py` items 6–7 also use scikit-learn if installed) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "The study was supported by the Science and Technology Incubation Program for Youth (STIY), managed by the Youth Promotion Science and Technology Center of the Ho Chi Minh City Communist Youth Union and the Department of Science and Technology of Ho Chi Minh City, under contract number “03/2024/HĐ-KHCNT-VƯ”."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
