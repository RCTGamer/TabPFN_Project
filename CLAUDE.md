# tabpfn-lab conventions

- Spec: `PROJECT_SPEC.md` is the source of truth; build order is its section 8.
- **Never import `tabpfn` (or `torch`) outside `src/tabpfn_lab/backends.py`.** Experiments talk to the `Backend` interface only.
- Anything that selects rows or fits weights sees training labels only: test features may be used at prediction time
  (routing, gating, `local_mix`), test labels never. Methods whose prediction for a row depends on other test rows
  carry `flags = "transductive"`. Tests enforce this.
- Everything is seeded; same config + seed must give bit-identical CSVs with the sklearn backend.
- Results are long-format with the schema in `validate.py`; run `validate_results` on anything you produce.
- New aggregator = one function + one line in `CLF_AGGREGATORS`/`REG_AGGREGATORS`. New coreset = one function + one line in `CORESET_METHODS`.
- New routed method (contexts per group of test rows, one fit per group) = one function returning `[(test_rows,
  train_idx)]` + one line in `routing.ROUTES`; add it to `routing.TRANSDUCTIVE` if it groups the test rows.

## CRUMB benchmark (paper protocol)

`routing.py` holds the CRUMB paper's methods as the paper describes them: `crumb_paper` (K = 20, RFF D = 64,
B = 50), `crumb_early_exit`, `micp` (gamma = 1, hard routing, no fine-tuning), `knn` (one fit per test query) and
the ablations `crumb_exact`, `crumb_centroid_nn`, `crumb_voronoi`, `crumb_cluster_uniform`, `crumb_global`. Uniform
is `random`. Each context is fitted once with all estimators and predicts only its routed test rows; a one-class
context is predicted directly. The older `crumb`/`crumb_perest` in `coresets.py` are our adaptation (K = 8, PCA,
class-coverage swaps), not the paper's method.
- Our two methods in the benchmark (`experiments.py`), both mixture of contexts on `experts_full`'s clusters
  (about 2 N / n clusters, importance-weighted space; a row is blended over the n_estimators experts nearest its
  nearest centre, one estimator per context): `experts_full_default` (gate temperature = median heuristic, contexts
  from all training rows) and `experts_full` (temperature fitted on a held-out 20% of the training rows). With one
  estimator there is no mixture and both are the nearest expert on all training rows. Rank reference: `experts_full`;
  `analyze --reference <method>` ranks against another. Experts pass contexts as per-estimator row lists
  (`SUBSAMPLE_SAMPLES`); tabpfn fits each estimator's preprocessing on its own rows, only global cleaning/encoding
  (and the regression target scaling) see all training rows. The paper's methods fit on the context rows directly.
- Expert fits (`_expert_outputs`): every context is fitted once, with one estimator and a seed of its own, and
  predicts every row it is an expert for; with K = n_estimators clusters all contexts go into one fit. Until
  2026-12-09 each centre had its own n_estimators fit, which fitted a context about n_estimators times: run 4's
  8-estimator `experts_full*` times are from that code (its 1-estimator rows are unchanged by the dedupe).
- Cluster-count sweep, `configs/crumb_bench_tabarena_k.yaml` (8 estimators, same splits): `experts_c4_default`,
  `experts_c8_default` (about 4 N / n and 8 N / n clusters), `experts_k8_default` / `experts_k8` (8 clusters,
  all 8 contexts per row in one fit) and `experts_full_default` again. Combine with run 4 (`--labels E8 E1 K`) and
  plot with `--filled K`. Comparing cluster counts on TabArena is fine; picking one by these ranks makes it tuning.
- Config options for the protocol: `test_max` (about 200 test queries), `train_max` (training-pool cap),
  `joint_seeds: true` (one seed drives split and selection), `rank_reference` (makes `analyze` print the paper's
  average-rank table and write `.analysis.ranks_<budget>.csv` and `.analysis.per_dataset_<budget>.csv`),
  `learning_curve_points: 0`, and the backend's `model_cache_size: 2` (tabpfn keeps the built model between fits).
- `configs/crumb_bench_tabarena.yaml` (8 estimators, the tabpfn default) and `_e1.yaml` (1 estimator): 51 TabArena
  datasets, ids and targets from the `tabarena` 0.1.0 package metadata. Check the data first with
  `python -m tabpfn_lab.cli datasets --config configs/crumb_bench_tabarena.yaml`; pipeline check:
  `configs/crumb_bench_smoke.yaml`.
- Both estimator counts in one ranking: `python -m tabpfn_lab.cli combine --csv results/tables/crumb_bench_tabarena.csv
  results/tables/crumb_bench_tabarena_e1.csv --labels E8 E1` (methods become `<method>@<label>`, 14 ranked per
  group; refuses runs whose test splits differ; writes `<first csv>_combined.analysis.ranks_<budget>.csv`).
  Rank vs time chart: `scripts/plot_rank_time.py` (extra `plot`) on one combined ranks table or one table per run.
- Open choices, documented in `routing.py`: train-fitted standardisation, median heuristic on 1000 training rows,
  Voronoi top-up, and the early-exit rule (the paper's "relative improvement" has no formula: `exit_mode`).

## Tests
- `pytest` — fast, sklearn backend only (tabpfn tests skip without tabpfn+CUDA).
- `pytest -m "not slow"` — skip simulation-heavy tests.
- `pytest -m tabpfn` — real model, on the GPU server.
- Keep `pytest` green after every change; run `python -m tabpfn_lab.cli aggregation --config configs/smoke.yaml` before long GPU runs.

## Results log

Facts from finished runs, not instructions. Append each new run: config, runs per dataset, main table, findings.
Runs A-D and 1-3: TabPFN 3.5 on one RTX A6000, **dev datasets only** (exploratory; the methods were designed after
looking at these datasets, so nothing here is a confirmed claim). 8 estimators, 1024 rows per context, baseline
`perest_random`. Lower is better: log loss for classification, RMSE for regression; values are means over runs.
Not recorded yet: the aggregation runs and `perest_shared`. Runs A-D below are from before runs 1-3; A is not an
8 x 1024 run. Results live on the A6000 server under `results/` (git-ignored): `tables/<name>.csv`,
`<name>.timing.csv`, `<name>.meta.json`, `<name>.failures.csv`, `<name>.analysis.*.csv`, and `logs/<name>.log`.

### A. `scaling_dev.yaml` as `scaling_a6000` (2026-10-28, 5 runs per dataset): context size x estimator count

Random nested contexts 512, 1024, 2048, ... up to all training rows, crossed with E = 1, 2, 4, 8; each cell its own
timed fit. Datasets (70/30 split): phoneme 3,782 train rows x 5 features, houses 14,448 x 8, electricity 31,718 x 8,
higgs 68,635 x 28.

| dataset | 512 rows, E=1 | full, E=1 | full, E=8 | seconds full E=1 / E=8 |
|---|---|---|---|---|
| electricity | 0.431 | 0.081 | 0.076 | 3.5 / 18.4 |
| higgs | 0.593 | 0.502 | 0.501 | 10.3 / 71.6 |
| houses | 51,133 | 37,559 | 37,187 | 2.1 / 8.0 |
| phoneme | 0.330 | 0.181 | 0.178 | 1.6 / 2.5 |

- More context beats more estimators at equal time (electricity: E=1 at 16,384 rows 0.125 in 2.3 s vs E=8 at 8,192
  rows 0.176 in 5.7 s). E beyond 2 adds little; on electricity E=2 was often better than E=8.
- electricity still improves about 30% per doubling at full size; higgs about 0.01 per doubling.
- `fit_seconds` is a near-constant 1.6 to 2 s per fit regardless of context size (likely model loading); time grows
  faster than linearly with context at large sizes (higgs E=8: 29 s at 32,768 rows, 72 s at 65,536).
- No out-of-memory on the A6000, including higgs full with E=8.

### B. `perest_dev.yaml` (2026-10-29, 9 runs per dataset): per-estimator contexts

| method | electricity | houses | phoneme | seconds (elec / houses / phon) |
|---|---|---|---|---|
| perest_random | 0.365 | 44,337 | 0.251 | 4.6 / 22.2 / 3.3 |
| perest_partition | 0.365 | 44,079 | 0.251 | 4.7 / 22.3 / 3.4 |
| builtin_subsample | 0.366 | 44,250 | 0.249 | 3.6 / 21.1 / 2.3 |
| perest_stratified | 0.366 | 44,356 | 0.253 | 4.7 / 21.8 / 3.2 |
| perest_representative | 0.368 | 44,209 | 0.253 | 4.7 / 21.8 / 3.2 |
| perest_kcenter | 0.458 | 49,571 | 0.323 | 9.9 / 22.3 / 4.0 |
| cluster_experts | 0.457 | 54,658 | 0.353 | 5.9 / 38.6 / 3.7 |
| cluster_experts+gate | 0.260 | 43,264 | 0.184 | (same cell) |
| local_mix_r0.5 | 0.282 | 43,305 | 0.211 | 18.2 / 36.1 / 16.8 |
| local_mix_r0.75 | 0.263 | 43,378 | 0.212 | 18.5 / 35.4 / 16.4 |
| local_mix_r0.9 | 0.258 | 43,695 | 0.215 | 17.8 / 36.3 / 16.2 |
| local_mix_r1 | 0.263 | 44,363 | 0.217 | 17.9 / 35.9 / 16.7 |
| full | 0.077 | 37,427 | 0.178 | 20.8 / 25.6 / 2.7 |

- All random-like variants (partition, builtin, stratified, representative) equal perest_random.
- kcenter hurts everywhere: farthest-point covers pick outliers and distort the row distribution.
- local_mix helps on all three; some random share is safer (houses: r0.5 gains, r1 none).
- cluster_experts+gate is best or equal-best and costs one fit; local_mix costs 8 fits (one per test group, about
  2 s fixed each), which dominates its time on phoneme.
- houses `cluster_experts` is slow only because its cell scores two regression rows (plain and gate); see the
  scoring note under "Harness checks".

### C. `perest_crumb.yaml` (2026-10-30, 9 runs per dataset): CRUMB recreation

perest_random and full match run B exactly (same splits and seeds), so B and C are directly comparable.

| method | electricity | houses | phoneme | seconds (elec / houses / phon) | gap closed (elec / houses / phon) |
|---|---|---|---|---|---|
| crumb | 0.234 | 43,584 | 0.177 | 25.3 / 43.0 / 22.6 | 45% / 11% / 101% |
| crumb_perest | 0.200 | 41,816 | 0.196 | 36.2 / 48.9 / 23.7 | 57% / 36% / 75% |
| (B) cluster_experts+gate | 0.260 | 43,264 | 0.184 | 5.9 / 38.6 / 3.7 | 37% / 16% / 91% |

- CRUMB beats local_mix on all three; crumb_perest is best on electricity and houses, crumb matches full on phoneme
  (with 3.8k train rows, crumb_perest's 70% candidate subsample removes useful rows).
- Costliest method: 8 fits plus herding (about 30 to 40 s of CPU per electricity cell). Both CRUMB rows are
  transductive.
- On these datasets `full` beats every 8 x 1024 method in quality and time (phoneme: equal quality, 8x faster).

### D. `scripts/resample_test.py` (2026-11, phoneme, 5 seeds, E = 1 and 8): duplicated or bootstrapped context

Training split inflated to 4x by exact duplication (`dup4`) or bootstrap (`boot4`), plus a same-size bootstrap
control (`boot1`), against the plain training set. Result as reported: no improvement over `full`; inflating the
context only added time. Numbers not logged here (rerun the script to print the table).

### 1. `perest_gate.yaml` (2026-11-16, 9 runs per dataset): gate temperature fitted on held-out training rows

| dataset | perest_random | cluster_experts | +gate (fixed) | _tuned | _tuned+heuristic | full |
|---|---|---|---|---|---|---|
| electricity | 0.365 | 0.457 | 0.260 | 0.231 | 0.257 | 0.077 |
| houses | 44,337 | 54,658 | 43,264 | 43,073 | 43,085 | 37,427 |
| phoneme | 0.251 | 0.353 | 0.184 | 0.200 | 0.200 | 0.178 |

- Without a gate, cluster experts lose to random contexts everywhere; with the fixed gate they win on all three.
- Tuning alone (`_tuned` vs `_tuned+heuristic`, identical experts) helped only electricity (0.257 to 0.231).
- phoneme lost 8% against the fixed gate because the 20% held-out slice shrinks a small training set.
- Fitted temperature, as a multiple of the median heuristic: 0.04 to 0.32 on electricity, 0.6 to 1.0 on houses,
  scattered on phoneme. The per-expert offset (`+bias`) added nothing.

### 2. `perest_gate_large.yaml` (2026-11-17, 6 runs per dataset): the same methods on six larger datasets

| dataset | perest_random | cluster_experts | +gate (fixed) | _tuned | _tuned+heuristic | full |
|---|---|---|---|---|---|---|
| electricity | 0.365 | 0.453 | 0.259 | 0.229 | 0.256 | 0.076 |
| jungle_chess | 0.331 | 0.642 | 0.413 | 0.263 | 0.417 | 0.113 |
| jannis | 0.719 | 0.867 | 0.790 | 0.707 | 0.784 | 0.577 |
| higgs | 0.552 | 0.578 | 0.562 | 0.553 | 0.562 | 0.500 |
| house_16H | 30,730 | 34,476 | 29,829 | 29,667 | 29,775 | 25,226 |
| fried | 1.005 | 1.085 | 1.038 | 1.015 | 1.026 | 0.999 |

- The fixed gate loses to random contexts on 4 of 6: it is not robust on large data.
- The tuned gate beats the fixed one on all 6; the fitted temperature was below the heuristic in 35 of 36 fits.
- `nearest_is_best` (share of held-out rows whose nearest expert is the best one) tracks the gain: about 0.6
  electricity, 0.52 jungle_chess, 0.35 jannis, 0.23 house_16H, 0.21 higgs, 0.11 fried (chance is 0.125).
- fried sits at its noise floor (RMSE about 1.0): full context gains only 0.6%, so no context method can gain.
- `full` fitted on all six without running out of GPU memory.

### 3. `perest_experts_large.yaml` (2026-11-17, 3 runs per dataset): more clusters, feature weighting, overlap

| dataset | perest_random | cluster_experts_tuned | experts_scaled | _weighted | _overlap | experts_full | full+hard | full+heuristic | full | gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| electricity | 0.369 | 0.228 | 0.128 | 0.127 | 0.109 | 0.107 | 0.109 | 0.139 | 0.077 | 90% |
| jungle_chess | 0.331 | 0.260 | 0.167 | 0.159 | 0.149 | 0.149 | 0.151 | 0.187 | 0.113 | 83% |
| jannis | 0.718 | 0.707 | 0.680 | 0.668 | 0.682 | 0.664 | 0.676 | 0.687 | 0.577 | 39% |
| higgs | 0.551 | 0.553 | 0.544 | 0.542 | 0.542 | 0.540 | 0.548 | 0.544 | 0.500 | 23% |
| house_16H | 30,735 | 29,439 | 29,157 | 28,721 | 28,435 | 28,052 | 28,273 | 28,669 | 25,237 | 49% |
| fried | 1.005 | 1.018 | 1.023 | 1.025 | 1.023 | 1.018 | 1.035 | 1.020 | 0.999 | none |

"Gap closed" = share of the distance from `perest_random` to `full` recovered by `experts_full`.

- Clusters (without / with overlap): electricity 30/59, jungle_chess 29/58, jannis 56/111, higgs 66/128 (the
  `max_clusters` cap), house_16H 14/28, fried 26/52.
- More clusters is the biggest gain (electricity 0.228 to 0.128). Overlap adds 11 to 15% on electricity and
  jungle_chess; weighting adds 1.5 to 5% on jungle_chess, jannis and house_16H. Both together are best wherever any
  variant beats random. Weighting did not raise `nearest_is_best` on higgs (about 0.20).
- The fitted soft gate beats nearest-expert-only (`+hard`) on all six by 1 to 2%, and the untuned gate by up to 23%.
  `+hard` uses one ensemble member, so it is weaker than real MICP (all 8 estimators on the nearest context).
- Cost: `total_seconds` of `experts_full` vs `full`: electricity 107 vs 24, jungle_chess 110 vs 17, jannis 220 vs 61,
  higgs 251 vs 70, house_16H 115 vs 29, fried 217 vs 57. At these sizes full context is better and 3.5 to 6x cheaper.
  Each context is currently processed in about 8 fits (once per neighbouring centre).

### 4. `crumb_bench_tabarena.yaml` and `_e1.yaml` (2026-12-06 to 12-08, 10 seeds per dataset): CRUMB paper protocol

First run outside the dev datasets: all 51 TabArena datasets (38 classification, 13 regression; houses is also a dev
dataset), the CRUMB paper's protocol (80/20 split, about 200 test queries per seed, n = 0.1 N per context, one
seed for split and selection, training pool capped at 100k). Ranked per (dataset, seed) by accuracy / RMSE, lower
rank is better; p = Holm-adjusted Wilcoxon on rank differences vs `experts_full`, over the 510 (dataset, seed)
groups / over the 51 dataset-mean ranks. Seconds = mean `total_seconds` per cell. No incomplete groups in either run.

| method | rank E=8 | p vs ours E=8 (groups / datasets) | acc % E=8 | seconds E=8 | rank E=1 | seconds E=1 |
|---|---|---|---|---|---|---|
| full | 2.39 | better, significant | 88.94 | 12.8 | 2.47 | 1.8 |
| knn | 3.19 | better, significant | 88.41 | 190.8 | 3.20 | 40.2 |
| experts_full_default | 4.04 | 0.43 / 0.35 | 88.13 | 21.8 | 4.08 | (same as experts_full) |
| crumb_paper | 4.06 | 0.44 / 0.85 | 87.73 | 25.9 | 4.12 | 7.0 |
| experts_full | 4.14 | reference | 87.97 | 22.1 | 4.08 | 7.2 |
| micp | 4.65 | 9.6e-5 / 0.013 (worse) | 87.46 | 10.4 | 4.57 | 2.9 |
| random | 5.53 | worse, significant | 86.19 | 2.1 | 5.49 | 1.1 |

- The paper's TabArena order is reproduced on TabPFN 3.5: full > knn > crumb > micp > uniform.
- Ours ties CRUMB (not significant with 8 or 1 estimators; E=1 p = 1 / 1) and beats MICP and random significantly
  with 8 estimators; with 1 estimator the gain over MICP is significant over groups (3.3e-4), not over datasets
  (0.055).
- The fitted gate temperature did not help: `experts_full_default` ranked slightly ahead of `experts_full` (the
  fitted gate holds out 20% of the training rows). With 1 estimator both are the nearest expert, as designed.
- knn beats every budgeted method at about 9x their time (about 195 fits per cell at E=8).
- Full context is best and cheaper than ours or CRUMB (12.8 s vs 22 to 26 s per cell at E=8): at TabArena sizes no
  0.1 N context method pays off.
- Mean RMSE (E=8: full 5,713, knn 6,054, crumb 6,095, ours 6,575 / 6,664 default, micp 7,386, random 7,608) is
  dominated by large-target datasets; use ranks.
- Wall time not recorded exactly (E=8 run: about 18 h when 41% of its cells were done, as reported).

Both runs ranked together (`cli combine --labels E8 E1`: 14 methods per group, ranks 1 to 14, p vs
`experts_full@E8`, Holm over 13 comparisons; `scripts/plot_rank_time.py` draws it):

| method | rank E=8 | rank E=1 | seconds E=8 / E=1 | p vs ours@E8, E=8 row (groups / datasets) |
|---|---|---|---|---|
| full | 4.16 | 4.60 | 12.8 / 1.8 | better, significant (E=1 row too) |
| knn | 5.70 | 6.01 | 190.8 / 40.2 | better, significant (E=1 row too) |
| crumb_paper | 7.53 | 7.83 | 25.9 / 7.0 | 0.88 / 1 |
| experts_full_default | 7.59 | 7.70 | 21.8 / 7.0 | 0.88 / 1 |
| experts_full | 7.80 | 7.70 | 22.1 / 7.2 | reference |
| micp | 8.67 | 8.74 | 10.4 / 2.9 | 0.0016 / 0.055 (worse) |
| random | 10.40 | 10.58 | 2.1 / 1.1 | worse, significant (E=1 row too) |

- Full context with 1 estimator (4.60 in 1.8 s) beats every 0.1 N method at either estimator count and is faster
  than all but random: with `random`, only full@E1, full@E8 and random@E1 are on the rank / time front.
- 8 estimators instead of 1 gains 0.07 to 0.44 ranks (most for full: 0.44, knn 0.30, crumb 0.30, ours default
  0.11) for 3 to 7x the time; fitted-temperature ours is better with 1 estimator (7.70) than with 8 (7.80).
- crumb@E8, ours (all four) and crumb@E1 sit within 0.3 ranks of each other with no significant difference; ours
  with 1 estimator (7.0 to 7.2 s) matches CRUMB with 8 (25.9 s) at about a quarter of the time.
- With 13 comparisons, ours@E8 vs micp@E8 is significant over groups (0.0016) but not over datasets (0.055).
- Logs: the E=8 run ran 2026-12-06 11:07 to 12-08 03:38 and the E=1 run 12-08 03:45 to 13:18, so they did not
  share the GPU and their times are comparable.

### 5. `crumb_bench_tabarena_k.yaml` (2026-12-09, 8.6 h, 10 seeds per dataset): cluster-count sweep, contexts fitted once

Same splits and seeds as run 4, 8 estimators, every expert context fitted once (`_expert_outputs`). Ranked with run 4
(`combine --labels E8 E1 K`: 20 methods, ranks 1 to 20, p vs `experts_full@E8` (run 4 code), Holm over 19).
`full@K` matches `full@E8` row for row (ranks 5.84 / 5.85, same accuracy and RMSE; at least one value differs by more
than 1e-9, GPU nondeterminism) and took 12.2 s vs 12.8 s, so the machine ran at run 4's speed.

| method | rank | seconds | fits | p vs ours@E8, run 4 (groups / datasets) |
|---|---|---|---|---|
| full@E8 / @E1 | 5.85 / 6.47 | 12.8 / 1.8 | 1 | better, significant |
| knn@E8 / @E1 | 8.06 / 8.49 | 190.8 / 40.2 | 195 | better, significant |
| experts_c8_default@K (~80 clusters) | 9.49 | 21.6 | 73 | 1.2e-7 / 0.0088 (better) |
| experts_c4_default@K (~40 clusters) | 10.28 | 12.4 | 37 | 0.024 / 0.66 |
| crumb_paper@E8 | 10.77 | 25.9 | 20 | 1 / 1 |
| experts_full_default@E8 (run 4 code) | 10.78 | 21.8 | 18 | 1 / 1 |
| experts_full_default@K (~20 clusters) | 10.88 | 7.4 | 19 | 1 / 1 |
| experts_full(_default)@E1 | 10.94 | 7.0 to 7.2 | 18 | 1 / 1 |
| experts_full@E8 (run 4 code) | 11.09 | 22.1 | 16 | reference |
| crumb_paper@E1 | 11.15 | 7.0 | 20 | 1 / 1 |
| experts_k8@K (8 clusters, fitted tau) | 11.94 | 4.0 | 1 | 0.012 / 0.13 (worse) |
| experts_k8_default@K (8 clusters) | 12.29 | 3.2 | 1 | 7.8e-4 / 0.063 (worse) |
| micp@E8 / @E1 | 12.40 / 12.47 | 10.4 / 2.9 | 9 | worse (datasets 0.063 / 0.13) |
| random@E8 / @E1 | 14.86 / 15.03 | 2.1 / 1.1 | 1 | worse, significant |

- More clusters is better, monotonically: about 20, 40, 80 clusters rank 10.88, 10.28, 9.49 (as run 3 found on the
  dev datasets). The best count is the largest tried, so the gain may continue.
- ~80 clusters ranks 1.3 ahead of CRUMB@E8 in less time (21.6 vs 25.9 s); ~40 clusters 0.5 ahead in half the time.
  Not tested directly against CRUMB yet (`combine --reference crumb_paper@E8`). Among 0.1 N methods ours now spans
  the rank / time front between MICP and kNN; CRUMB is off it. full@E1 still beats every 0.1 N method (6.47, 1.8 s).
- The dedupe kept the rank (10.78 run 4 code, 10.88 now) and cut the time from 21.8 to 7.4 s.
- 8 clusters (one fit) is about MICP's quality at about MICP@E1's time; the fitted temperature helps there (11.94 vs
  12.29), unlike with 20 clusters in run 4.
- Mean RMSE: ~80 clusters 6,607 vs CRUMB 6,095 (dominated by large-target datasets): check ranks per task.
- The sweep compares cluster counts on TabArena; a count chosen from it is tuned on TabArena.

Ours vs CRUMB directly (`scripts/crumb_checks.py`, 2026-12-18; the pairs were chosen after seeing the sweep). Each
pair ranked on its own; datasets ahead / behind on the pair's mean rank; p = dataset-level Wilcoxon, Holm over the
4 pairs within each task (overall / classification / regression):

| pair | datasets ahead / behind (all) | p all | classification ahead / behind, p | regression ahead / behind, p |
|---|---|---|---|---|
| ~80 clusters@K vs crumb@E8 | 28 / 15 | 0.040 | 22 / 11, 0.0097 | 6 / 4, 1 |
| ~40 clusters@K vs crumb@E8 | 25 / 20 | 1 | 22 / 14, 0.22 | 3 / 6, 1 |
| ~20 clusters@K vs crumb@E8 | 23 / 20 | 1 | 22 / 8, 0.064 | 1 / 12, 0.077 |
| ~20 clusters@E1 vs crumb@E1 (same context budget per row) | 22 / 26 | 1 | 18 / 18, 0.38 | 4 / 8, 1 |

- In the joint 20-method ranking with CRUMB@E8 as the reference (Holm over 19), ~80 clusters is better over groups
  (3.0e-4) but not over datasets (0.12); only full and knn beat CRUMB per dataset.
- Ours is stronger on classification at every cluster count and weaker on regression with few clusters; more
  clusters fixes regression (mean regression rank in the joint ranking: ~20 clusters 16.3, ~40 13.0, ~80 11.3,
  CRUMB@E8 12.0; those ranks also counted the `+hard`/`+heuristic` diagnostic rows, 26 rows in all, a script bug
  fixed since).
- RMSE of ~80 clusters over CRUMB's per regression dataset: geometric mean 0.968 (ours 3% lower); the mean-RMSE
  gap comes from diamonds (1.11) and miami_housing (1.09), large-target datasets. airfoil 0.70, QSAR-TID-11 0.84.
- With one estimator and the same context budget per row, ours ties CRUMB at the same time (7.0 s) without
  grouping the test rows (ours is not transductive).
- The preprocessing asymmetry (our fits see all training rows in global cleaning/encoding and target scaling) is not
  ruled out: ours is not ahead on regression, where target scaling would help most, but classification, where ours
  wins, also gets the global encoding. Only a rerun with context-only preprocessing settles it.

### Harness checks and known issues

- On the GPU server the real-model tests pass on an RTX A6000.
- Resume counts a cell as done if any of its rows exist, so a run killed mid-write can drop rows, and
  `validate_results` does not check that every cell has all its metrics. A half-written last line makes the CSV
  unreadable once resume appends to it.
- `plan` can never pass for `coreset.yaml`: with 5 confirm datasets the smallest two-sided sign-test p is 0.0625.
  A confirm set needs at least 6 datasets per task.
- `total_seconds` includes about 21 s of scoring per result row on regression; use `fit_seconds + predict_seconds`
  for model cost.

### Related work (from the papers, not our runs)

- CRUMB (Heredge et al., arXiv 2606.11473): standardised raw features, k-means on the test rows (K = 20), greedy MMD
  herding with an RBF kernel and median-heuristic bandwidth, context n = 0.1 N. Our `crumb` matches except K = 8,
  a fixed 1024-row budget and exact herding. On TabArena it beat MICP, which beat uniform subsampling.
- MICP (MixturePFN): k-means on the training rows into N / n clusters, one support set per cluster, hard routing to
  the nearest centre. This is `cluster_experts` with hard routing and a scaled cluster count.
- QCOC (arXiv 2610.11784): retrieval in a learned embedding space did no better than standardised raw features;
  most of CRUMB's gain came from grouping the queries rather than from the herding.

## Viewing a run (on the server, repo root, `.venv` active)
- Status: `pgrep -u $USER -af tabpfn_lab.cli`; `tail -2 results/logs/<name>.log`;
  `python -m tabpfn_lab.cli validate --csv results/tables/<name>.csv`.
- Tables: `python -m tabpfn_lab.cli analyze --csv results/tables/<name>.csv`. Scaling writes `.analysis.summary.csv`,
  `.analysis.context_steps.csv`, `.analysis.estimator_steps.csv`; perest runs write `.analysis.dev.csv` (paired vs
  the config's baseline, Holm-adjusted, with mean seconds).
- Compare perest runs by concatenating their `.analysis.dev.csv` files (same splits and seeds give identical
  perest_random and full rows). Cost: group `<name>.timing.csv` by dataset and method over fit, predict, selection
  and total seconds and n_fits.
