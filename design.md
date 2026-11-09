# Design: Human-approved monitoring layer for federated fleet predictive maintenance

Last updated: 2026-11-08. Status: planning; Step 0 done, Step 1 in progress (loader and audit built and run locally; labels, windowing and node splits to do).

## 0. How to use this file

This file lets anyone (a person, or another Claude account) continue the project without the original conversation.
- Treat it as a plan, not as established fact. Items marked **UNVERIFIED** must be checked before use.
- Do not strengthen the claims in section 9. When unsure, hedge ("in the literature we reviewed, we did not find...").
- Keep problem documentation and solution documentation separate; keep bullets compact.

## 1. Goal

> Build and test a human-approved monitoring layer for federated training that detects faulty or drifting nodes (fleets), records the measured evidence behind each decision, and is scored against injected faults with known causes.

Success looks like (measurable):
- Cause identified correctly in X of Y injected faults (X, Y reported with multiple seeds).
- Faster recovery of the global model than with no layer and than with the baselines below.
- Every decision has a complete record: evidence, proposed action, human approval, outcome.

## 2. Decisions

Decided by the project owner:
- Domain: automotive fleets (chosen so the project is clearly distinct from earlier clinical federated work).
- Main model: a 1D-CNN (so FedDebug can serve as a baseline).
- Data: NASA C-MAPSS (simulated) and SCANIA Component X (real trucks).
- No HMAC or audit-trail encryption in this project. Do not claim encryption.
- Target folder: `/Users/abhisakhsarma/Software_Engineering/DSR/FL`.
- Framework: Flower (simulation for experiments, Docker Compose for the deployment demo). Confirmed 2026-11-08. Reasons: FedDebug baseline exists in Flower [4]; same app runs in simulation and deployment. Alternatives considered and not chosen: FedML (no FedDebug baseline), NVIDIA FLARE (not researched).
- Framing A: the monitoring layer is the contribution; the federated network is the testbed. Confirmed 2026-11-08. The network is built stepwise (Steps 1 to 5), kept standard and reproducible; success is judged on the layer (Steps 7 and 8).

Proposed, not yet confirmed (confirm before building):
- (none at the moment)

Considered and not chosen (keep as notes):
- Finance/AML with IBM AMLworld: strongest buyer evidence, but cross-bank graph patterns are hard for weights-only FL.
- Federated visual inspection: clearer cost story, but crowded and heavier on compute and data.
- Tree models (XGBoost): planned only as a later extension, with model-agnostic signals.

## 3. Problem and evidence (problem documentation)

Why needed:
- Manufacturers tend to keep operational data to themselves; open real fleet data is scarce [1].
- Vehicles contribute unequal data and drop out; aggregation can be made tolerant of both [2].
- When a shared model gets worse, finding the responsible rounds and clients is a pain point, often trial and error [3].
- A fleet-FL vendor states that most transportation FL efforts stay at pilot stage because of operational barriers [11] (vendor claim).

What already exists:
- Dropout and uneven-data tolerant aggregation: DAAFL [2].
- Faulty-client localization and removal: FedDebug [3], available as a Flower baseline [4] (image CNN demo).
- Basic FL dashboards and alarms exist (Flower monitoring library, Singapore GovTech practice guide).
- Agentic FL orchestration is an active 2026 research area [8], [9].

Gap (hedged): in the literature reviewed, no layer was found that, for industrial fleet data, stores measured evidence, proposed action, human approval and outcome as one auditable decision record, or that is tested on non-image data. Absence in a few searches is not proof; run a systematic search before submission.

## 4. Solution outline (solution documentation)

Two layers:
- **Federated network:** nodes (one per fleet) train a 1D-CNN locally, a server aggregates (FedAvg first). Not novel; it is the testbed.
- **Monitoring and decision layer (the contribution):**
  - Inputs per round: update norms, validation metrics, participation history, drift statistics.
  - Deterministic detectors decide what is a fault. Any language-model text is explanation only and never changes a decision.
  - Output: a decision record (evidence, proposed action, approver, outcome). Human approves; system can roll back to the last good global model.

## 5. Data plan

- **C-MAPSS:** FD001 to FD004 as four nodes (different operating conditions and fault modes). Starting window: 80 cycles (as in [2]). Split by engine unit, not by random rows, to avoid leakage (design choice; confirm).
- **SCANIA Component X:** use as the realism check after the pipeline works. **UNVERIFIED:** the exact prediction task and how to form fleets; read the data article [1] first. Variables are anonymized. Download is large (about 1.5 GiB).
- Raw data stays out of git. See `data/README.md` for sources and licences. SCANIA is CC BY 4.0. NASA C-MAPSS: the catalog record lists public access but no licence information (checked 2026-11-08), so treat it as no explicit licence: do not redistribute the data or derived datasets (see `data/README.md`).

## 5a. Observations from the real data (plots, 2026-11-08)

Source and limits: the owner's degradation plots for FD001 to FD004 from `src/loader/explore.py` (per-condition z-score, x = cycle number, 5 sampled engines per subset, pooled Spearman r of each sensor with RUL capped at 125) and, from the owner's run of 2026-11-08, the printed tables (pooled r, per-engine rising/falling counts, window and node sizes, KS). The pooled r values first read from the plots were confirmed against the printed Spearman table. Per-sensor table: `data/README.md`. Tags: [seen] visible in a plot or table; [reading] interpretation; [UNVERIFIED] needs a check. The plots show 5 engines per subset only (FD001/FD003 units 1, 26, 51, 75, 100; FD002 units 1, 66, 131, 195, 260; FD004 units 1, 63, 125, 187, 249); the counts cover all engines.

Observations:
- O1 [seen, corrected 2026-11-08]: at the pooled level nine sensors (2, 3, 4, 8, 9, 11, 13, 14, 17) have negative r in all four subsets, but per engine they differ. Sensors 2, 3, 4, 11, 17 rise for EVERY engine in every subset (e.g. 100/0/0 in FD001, 249/0/0 in FD004). Sensors 8 and 13 rise for most engines (75 to 96 percent), the rest flat. Sensors 9 and 14 are mixed (FD001 sensor 14: 50 rising, 24 falling, 26 flat), so their small pooled r hides engine-to-engine variation. Sensors 2, 3, 4 are temperatures at the LPC, HPC and LPT outlets [reading: wear raises them].
- O2 [seen on all engines]: five sensors (7, 12, 15, 20, 21) have |r| of about 0.45 to 0.70 in FD001 and FD002 but about 0.04 to 0.12 in FD003 and FD004. Per-engine counts (rising/falling/flat, first versus last 30 cycles, threshold 0.5 z): in FD001 and FD002 every engine falls on sensors 20 and 21 and rises on sensor 15 (FD001 sensor 20: 0/100/0). In FD003, sensors 20 and 21 split 44 rising / 56 falling and sensor 15 splits 56 rising / 44 falling; in FD004, sensors 20 and 21 split 101 rising / 148 falling and sensor 15 148 / 101. Sensors 7, 10 and 12 show the same group sizes (44 rising in FD003, 101 in FD004; the rest flat or falling). So FD003 and FD004 each hold two engine groups with opposite sensor trends: 44 and 56 engines in FD003, 101 and 148 in FD004. [reading] the two groups are the two fault modes (HPC and fan degradation) and the larger group behaves like FD001 (one HPC fault mode). [UNVERIFIED]: that the same engines form the group on every sensor (only the counts agree); group labels are not in the data. A group label derived from late-life trends uses future information, so use it for analysis only, never as a model input. Do NOT select features by pooled r.
- O3 [seen]: sensors 1, 5, 18, 19 are constant in every subset (sensors 1 and 5 show 1e-14 to 1e-16 rounding noise after z-scoring: drop constant columns BEFORE normalising). Sensors 6, 10, 16 take few discrete levels and look erratic after per-condition z-scoring (in FD004 each engine sits at its own level). Per engine: sensor 6 rises for 239 of 260 FD002 engines (22 of 100 in FD001, none in FD004); sensor 10 rises only for the 44 (FD003) and 101 (FD004) engines of the group in O2; sensor 16 is flat for most engines. [reading] sensor 6 may carry a weak quantised signal and sensor 10 may mark the fault-mode group; keep both out of the working set for now and test adding 6 and 10 as an ablation. [UNVERIFIED]: distinct values per condition not yet checked.
- O4 [reading]: working feature set (proposed, not final): sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21 (14 sensors). It matches a 14-sensor selection used in the literature (PEFT-MuTS, arXiv:2601.22631). One shared set for all nodes, because the CNN input shape is fixed.
- O5 [seen]: engines differ inside one node. FD001 unit 51 shoots up to 6 to 8 on sensors 8, 9, 13, 14 near its end while units 1, 75, 100 barely move; short-lived engines rise faster. [reading] initial wear differs (NASA readme). Normal engine-to-engine variation is not a fault.
- O6 [seen]: FD002 and FD004 operating conditions switch from cycle to cycle inside one engine (see `data/README.md`); per-condition normalisation is needed.
- O7 [seen]: the all-engine median flattens at late cycles (survivor bias: only slow engines remain). Use the `--aligned` plots to judge trends.
- O8 [seen, UNCONFIRMED]: possible natural anomalies: FD003 unit 75 shows a one-cycle drop to about -6 near cycle 45 in sensors 8 and 13 at the same time; FD004 unit 1 shows early downward spikes to about -6 in sensors 8 and 13. [reading] sensors 8 and 13 are physical and corrected fan speed, so probably one event seen twice. [UNVERIFIED]: raw rows not inspected. If confirmed, C-MAPSS is not perfectly clean and the "clean control" assumption needs a note.

- O9 [seen, reading]: in FD002 and FD004 the operating condition changes in 74 to 91 percent of consecutive cycles (median 82.5 and 82.4 percent). If every cycle drew its condition independently with the shares in `docs/data_audit.md` (about 25 percent for one condition, about 15 percent for each of the other five), the expected rate would be 1 minus the sum of squared shares, about 82.5 percent. [reading] conditions look randomly drawn per cycle, with no persistence, so every window mixes regimes. Per-condition normalisation is essential; adding the condition (or the settings) as a model input is an ablation to test.
- O10 [seen]: test engines shorter than the window: for L=30 there are 0 / 6 / 0 / 11 (FD001 to FD004; 17 of 707 test engines); for L=80 there are 23 / 71 / 14 / 42 (150 of 707, 21 percent). Training windows at L=30 (stride 1): 17,731 / 46,219 / 21,820 / 54,028. Evidence for a window near 30 (decision for 1d).
- O11 [seen]: early-life (first 30 cycles) train versus test distributions are close: KS statistic at most 0.12 for every sensor (largest: FD003 sensor 9, 0.12; sensor 14, 0.10). No sign of a train-test shift in the healthy phase.

Implications for federated training generation (to test, not results):
- Same 14-sensor input on every node; drop constant columns, then normalise inside each node, per operating condition, from that node's own training engines.
- Non-IID structure: FD001 and FD002 have one-directional sensor-failure relations; FD003 and FD004 each mix two engine groups with opposite trends (44/56 engines and 101/148 engines, O2). Hypothesis for Steps 2 and 3: a local-only model transfers poorly across nodes, and FD003/FD004 are the hardest nodes for FedAvg.
- Keep natural node sizes (100 / 260 / 100 / 249 engines); report per-node metrics, not only an average.

Implications for control-layer testing (to test, not results):
- False-flag control: ordinary engine-to-engine variation (O5) and the two-behaviour mix in FD003/FD004 (O2) can look like outliers to a median-based detector. Measure the false-flag rate on clean runs for every node.
- An injected drift on a trending sensor (2, 3, 4, 11, 15, 17, ...) looks like real degradation. Choose drift targets on purpose (trending and non-trending), and log sensor, size and start round as ground truth.
- Redundant sensor pairs (8 and 13, 9 and 14) move together, so a fault in one shows in the other. Injectors and detectors should account for it.
- Avoid detectors that compare engines at the same cycle number without allowing for end of life (O7).

Open checks (cheap, before Step 2): (a) print raw rows of FD003 unit 75 cycles 40 to 50 and FD004 unit 1 cycles 10 to 40; (b) distinct values per operating condition for sensors 5, 6, 10, 16; (e) derive a per-engine group label (sign of the sensor 20 change) and check that sensors 7, 10, 12, 15, 21 agree with it in FD003 and FD004. Done 2026-11-08: (c) per-engine rising/falling counts (see O2); (d) the printed Spearman table equals the plot titles.

## 6. Stepwise build and tests

Do steps in order. Do not start a step until the previous step's tests pass. Steps 1 to 5 alone make a complete, honest project.

| Step | Build | Test / exit criterion |
|---|---|---|
| 0 Repo | Pin Flower and library versions, `.gitignore`, empty test run in CI | Clean clone installs; `pytest` runs; no data tracked in git |
| 1 Data | Download scripts, C-MAPSS loader, windowing, per-node splits | Row counts match raw files; RUL labels correct on a hand-built toy case; no engine appears in both train and test |
| 2 Baselines | 1D-CNN: local-only and centralized | Beats a trivial predictor (mean RUL); repeat runs stay within tolerance; metrics logged (RMSE, MAPE) |
| 3 Federation | Flower simulation with FedAvg, four nodes | Result ordering reported against local-only and centralized, with multiple seeds; if FedAvg falls outside that range, explain why |
| 4 Faults | Injectors: sensor drift, corrupted update, dropout and stale update | Each injector affects only the targeted node and round; ground truth logged; reproducible from a seed |
| 5 Damage | Run faults with no layer | Report how much each fault hurts the global model. If it does not hurt, the layer has no job: stop and rethink |
| 6 Baselines (prior art) | FedDebug check, then adapted FedDebug; DAAFL-style aggregator from [2] | First reproduce FedDebug on its own image demo; then test on 1D-CNN windows and report successes and failures honestly |
| 7 Layer v1 | Detectors, decision record, approval gate, rollback | Detection precision and recall against injected ground truth; time to detect in rounds; every record passes a schema check; rollback restores the previous model exactly |
| 8 Evaluation | Compare layer vs no layer vs FedDebug (vs DAAFL aggregator) | Cause-identification rate X of Y; recovery rounds; false-flag rate; multiple seeds with variability |
| 9 MLOps | Docker Compose, one container per node, experiment tracking, CI | Container run matches simulation within tolerance; full run reproducible from a clean clone |
| 10 SCANIA | Same pipeline on SCANIA | Report as a realism check, with the limits stated |
| 11 Business check (parallel) | 5 interviews, one-page value estimate | Decision rule set in advance: pain at 3 or more of 5 means "prototype"; otherwise "engineering showcase" |

**Step status:** Step 0 done (2026-11-08). Step 1 in progress (1a to 1b done, data audit done; 1c labels, 1d windowing and splits, 1e four nodes still to do). Steps 2 to 11 not started.

Optional, only after step 8: tree models with model-agnostic signals (validation recall on a probe set, mean predicted score, participation); a LangGraph agent for explanations; differential privacy.

## 7. Risks and honest limits

- Simulated fleets (C-MAPSS is aircraft engines, not cars); no real multi-company data.
- FedDebug may not carry over to time-series CNNs; treat as an adapted baseline.
- Flower asynchronous support not found in checked docs; a DAAFL baseline likely needs a custom strategy (inference). Flower's package metadata lists Apache-2.0 (secondary source); read the licence text and Docker image terms before closing this item (**UNVERIFIED**).
- Flower changes quickly: pin an exact version in Step 0 (runtime apps enforce matching major.minor versions), use Python 3.11 or newer, launch simulations with `flwr run`, and set the number of simulated nodes explicitly (4 for C-MAPSS) because the default has changed. The FedDebug baseline may need an older Flower version in a separate environment (check in Step 6).
- No evidence yet that anyone would pay. Present as a prototype of a documented technical problem.
- Possible weakness to test: in DAAFL, a long-absent client gets a large weight (up to 1), so a faulty reconnecting node could overwrite the global model (own reading of Eq. 6 in [2]; unverified experimentally).

## 8. Business-value validation

Competition check done: basic FL monitoring exists; the differentiator must be the evidence-to-decision record, not dashboards. Remaining: interview about 5 people (FL platform engineers, fleet ML teams, bank model-risk analysts) on how they find the faulty node, how long it takes, what it costs, and whether exclusions are recorded and approved.

## 9. What not to claim

- "No one has solved this", "first", "proven demand", "encrypted", "matches or exceeds centralized".
- Compliance with Catena-X, VDA or the EU AI Act. Use "motivated by" or "aligned with the direction of".
- That faults or drift hurt fleets in general; only report what step 5 measures.

## 10. References (verify details marked UNVERIFIED)

[1] Z. Kharazian, T. Lindgren, S. Magnusson, O. Steinert, and O. Andersson Reyna, "SCANIA Component X dataset: A real-world multivariate time series dataset for predictive maintenance," Scientific Data, vol. 12, no. 1, p. 493, 2025. https://doi.org/10.1038/s41597-025-04802-6

[2] L. von Wahl, N. Heidenreich, P. Mitra, M. Nolting, and N. Tempelmeier, "Data disparity and temporal unavailability aware asynchronous federated learning for predictive maintenance on transportation fleets," Proc. AAAI Conf. Artif. Intell., vol. 38, no. 14, pp. 15420-15428, 2024. https://doi.org/10.1609/aaai.v38i14.29467

[3] W. Gill, A. Anwar, and M. A. Gulzar, "FedDebug: Systematic debugging for federated learning applications," in Proc. IEEE/ACM 45th Int. Conf. Software Engineering (ICSE), 2023, pp. 512-523. arXiv:2301.03553. (UNVERIFIED: DOI)

[4] Flower, "FedDebug: Systematic debugging for federated learning applications," Flower Baselines documentation. https://flower.ai/docs/baselines/feddebug.html

[5] A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," in Proc. Int. Conf. Prognostics and Health Management (PHM08), 2008, pp. 1-9. (UNVERIFIED: DOI)

[6] T. Lindgren, O. Steinert, O. Andersson Reyna, Z. Kharazian, and S. Magnusson, "SCANIA Component X dataset" (Version 3) [Data set], Scania CV AB; Swedish National Data Service, 2025. https://doi.org/10.5878/bnh5-ka77 (CC BY 4.0)

[7] NASA Prognostics Center of Excellence, "CMAPSS jet engine simulated data" [Data set], NASA Open Data Portal. https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data (Catalog record lists public access and no licence information, checked 2026-11-08; download file `CMAPSSData.zip`.)

[8] R. O. Jarczewski, G. U. Talasso, L. Villas, and A. M. de Souza, "Agentic federated learning: The future of distributed training orchestration," arXiv:2604.04895, 2026 (preprint).

[9] J. Wu, Z. Wang, J. Zhou, Q. Ye, and S. Drew, "FL-MAESTRO: Multi-agent LLM orchestration for resource-constrained federated learning," arXiv:2608.20518, 2026 (preprint).

[10] V. Shejwalkar, A. Houmansadr, P. Kairouz, and D. Ramage, "Back to the drawing board: A critical evaluation of poisoning attacks on production federated learning," IEEE Symp. Security and Privacy, 2022. arXiv:2108.10241. (Reason to focus on operational faults, not attackers.)

[11] Rhino Federated Computing, session abstract on production federated learning for automotive fleets, DRIVN conference session gallery (Software-Defined Vehicles, Digital Twins, and Connected AI Platforms). (UNVERIFIED: full citation; vendor source.)

[12] E. Altman et al., "Realistic synthetic financial transactions for anti-money laundering models," NeurIPS Datasets and Benchmarks, 2023. arXiv:2306.16424. (Alternative domain; data under CDLA-Sharing-1.0 per IBM repository; terms UNVERIFIED.)

[13] Swift, "Swift-led experiments reveal blueprint for collaborative fraud defence using AI." https://www.swift.com/news-events/news/swift-led-experiments-reveal-blueprint-collaborative-fraud-defence-using-ai (commercial-pull evidence for cross-institution learning; trials used artificial data.)

[14] Regulation (EU) 2024/1689 (AI Act), Articles 12 and 14; Regulation (EU) 2023/2854 (Data Act). (UNVERIFIED on EUR-Lex; cite the Official Journal version.)

## 11. Progress log (newest last)

Rule: this file is the shared reference for every Claude account working on the project. Before starting work, read it; after finishing a piece of work, add one dated line here (what was done, what step it belongs to, what is next). Update section 6 only when a step's exit criterion has actually passed.

- 2026-11-08: Folder reviewed (README, design, claims register, data README). Planning only; src/, tests/, experiments/ and docker/ are empty scaffolding. No step in section 6 started. Next: confirm Flower and Framing A (section 2), then Step 0.
- 2026-11-08: Flower confirmed as the framework (section 2); licence and version notes added to section 7. Framing A still unconfirmed. Next: Step 0 (pin Flower version from PyPI at that time, Python 3.11+).
- 2026-11-08: Step 0 files written, NOT yet verified: `pyproject.toml` (flwr[simulation]==1.35.0, Python >=3.11,<3.14, only numpy and pytest otherwise), `tests/test_smoke.py` (Python range, Flower pin, numpy, no data tracked in git), `.github/workflows/ci.yml` (Python 3.12). Flower 1.35.0 was the latest release shown on PyPI at the time; compatibility of 1.35.0 with Python 3.13 and with the FedDebug baseline is unchecked. Step 0 exit criterion (clean clone installs, `pytest` passes, CI green) still needs a run on the owner's machine. Next: run it, then generate `requirements-lock.txt` from the clean environment.
- 2026-11-08: Step 0 run on owner's Mac (Python 3.12.8, fresh venv): install OK; Flower pin, Python range and numpy tests passed. The git-tracking test failed only because the folder was not yet a git repository; the test now skips with a message in that case. Still open for Step 0: `git init` and first commit, rerun `pytest` (expect 3 passed, then 4 passed once a repo exists), generate `requirements-lock.txt`, first green CI run on GitHub.
- 2026-11-08: Step 0 local result: `pytest` 4 passed (Python 3.12.8, Flower 1.35.0, git repo present). Two DeprecationWarnings from typer/click inside Flower's dependencies; harmless, not our code. (`requirements-lock.txt` committed; no editable-install line in it). Next: confirm Framing A (section 2), then Step 1 (data download scripts, C-MAPSS loader, windowing, per-node splits).
- 2026-11-08: Step 0 DONE. Repo pushed to GitHub; CI run succeeded (owner reports two warnings, same typer/click deprecations as locally); `.egg-info` removed from git and `*.egg-info/`, `build/`, `dist/` added to `.gitignore`. Exit criterion met: clean install, `pytest` passes, no data tracked in git. Next: confirm Framing A, then Step 1.
- 2026-11-08: Layout note. `data/` at the repo root holds data files and notes (raw and processed data not committed). The code that downloads and prepares data lives in `src/loader/` (renamed from `src/data/` to avoid two folders called `data`). At the time of this entry the folder on disk was still spelled `losder` (typo); owner to rename it to `loader` with `git mv src/losder src/loader`. Check the spelling before writing code there.
- 2026-11-08: Framing A confirmed by the owner (section 2): the monitoring layer is the contribution, the federated network is the testbed, built stepwise. No open items in section 2. Next: Step 1 in sub-steps (1a NASA terms-of-use check and download script, 1b FD001 loader with row-count check, 1c RUL labels on a toy case, 1d windowing and split by engine unit, 1e FD002 to FD004 as four nodes).
- 2026-11-08: Step 1a (terms): NASA C-MAPSS catalog record lists public access and no licence information; rule set to keep data out of git and not redistribute data or derived datasets (`data/README.md`, section 5, reference [7] updated). Owner will download `CMAPSSData.zip` manually into `data/raw/cmapss/`. Not yet done: the download itself, and the `src/losder` -> `src/loader` rename (still misspelled on disk at last check). Next: 1b, FD001 loader with row-count check, once the files are in place.
- 2026-11-08: Data files received at `data/CMAPSSData/` (12 data files FD001 to FD004 train/test/RUL, plus NASA `readme.txt` and the PHM08 PDF). All expected files present. PROBLEM: that location is NOT covered by `.gitignore` (only `data/raw/` and `data/processed/` are). Fix: move to `data/raw/cmapss/`; check `git ls-files data` and untrack if committed. The smoke test now fails if anything under `data/` except `data/README.md` is tracked. NASA `readme.txt` seems to swap the FD004 train/test engine counts (248/249); trust the loader's counts, check with `wc`/unique unit ids.
- 2026-11-08: Correction to the previous data entry: the owner moved the data to `data/raw/` (git-ignored), so the ignore problem is resolved. The 14 files are identical in size to the earlier listing. The folder is spelled `data/raw/cmapass` (typo; intended `cmapss`, as in `data/README.md`). Code must use whichever spelling is on disk; rename to `cmapss` preferred. `src/losder` was also still misspelled at this check.
- 2026-11-08: Step 1b files written, NOT yet run: `src/loader/__init__.py`, `src/loader/cmapss.py` (`load_split`, `load_rul`; reads any whitespace-separated file with 26 columns, rejects wrong column counts and missing values), `tests/test_loader_cmapss.py` (toy tests with hand-built files run everywhere; tests on real files in `data/raw/cmapss/` are skipped if the data is absent, e.g. in CI). `pyproject.toml`: added `pandas>=2.2.3` and `pythonpath = ["src"]` for pytest (so `import loader` works in tests; no package install needed). Folder renames confirmed on disk: `src/loader/`, `data/raw/cmapss/`. Next: owner runs `pip install -e ".[dev]"` and `pytest`, regenerates `requirements-lock.txt`; then 1c (RUL labels on a toy case).
- 2026-11-08: Step 1b local result: `pytest` all passed on owner's Mac (19 loader tests + 4 smoke tests, none skipped, so the real-data tests on `data/raw/cmapss/` ran). Confirmed on the real files: FD001 row counts equal raw line counts, 100 train and 100 test engines, units and cycles contiguous for all four subsets (train and test), one RUL value per test engine for all four subsets. Still to do for 1b: commit and push, regenerate `requirements-lock.txt` (pandas added), confirm CI is green (toy tests only; real-data tests skip there). Next: 1c, RUL labels for training engines on a hand-built toy case.
- 2026-11-08: Read `data/raw/cmapss/readme.txt` against the files. FD004 engine counts in NASA's readme are swapped: files have 249 train and 248 test engines (readme says 248/249). Readme also says "sensor measurement 26" but there are 21 sensors (26 columns total). Recorded in `data/README.md`. Per-subset conditions and fault modes (from the readme) are useful for the node design: FD001 one condition + HPC degradation; FD002 six conditions + HPC; FD003 one condition + HPC and fan degradation; FD004 six conditions + HPC and fan degradation. Also confirmed by reading files: train engine 1 = 192 cycles (RUL label 191 at cycle 1, 0 at cycle 192); test engine 1 = 31 cycles with true RUL 112 from `RUL_FD001.txt` (unit numbers restart in each file; train unit 1 and test unit 1 are different engines). Next: 1c, RUL labels, tested with a toy engine plus these two real examples.
- 2026-11-08: Audit of NASA readme engine counts for all four subsets (last unit per file): FD001 100/100, FD002 260/259, FD003 100/100 match the readme; FD004 is 249 train / 248 test (readme swapped). Recorded in `data/README.md`. Open audit items: number of distinct operating conditions per subset (readme: 1, 6, 1, 6) and fault modes (cannot be checked from the files directly; the labels do not state the fault mode).
- 2026-11-08: Data-audit work added to Step 1 (owner wants the data understood before modelling). Files written, NOT yet run: `src/loader/audit.py` (engine counts and lengths, test full life = observed cycles + RUL, distinct operating conditions, constant columns, duplicate rows; `PYTHONPATH=src python -m loader.audit` prints a markdown report of numbers only) and `tests/test_audit.py` (5 toy tests, run in CI). Plan: owner runs the audit locally, saves the output to `docs/data_audit.md`, and the results are compared with NASA's readme (conditions 1/6/1/6). Later data-understanding items, before Step 2: how sensors change with remaining life, per-operating-condition normalisation for FD002 and FD004 (six conditions), and how train and test distributions compare.
- 2026-11-08: Audit run by owner, output in `docs/data_audit.md`. Findings: (1) Operating conditions match NASA's readme: 1 / 6 / 1 / 6 for FD001 to FD004; the six conditions are (0,0,100), (10,0.25,100), (20,0.7,100), (25,0.62,60), (35,0.84,100), (42,0.84,100) in setting_1/2/3. (2) The condition (42, 0.84, 100) holds about 25% of rows in FD002 and FD004; each of the other five holds about 15%. Cause not investigated. (3) Constant columns in train differ by subset: FD001 has setting_3 and sensors 1, 5, 10, 16, 18, 19; FD003 has setting_3 and sensors 1, 5, 16, 18, 19 (sensor_10 varies in FD003); FD002 and FD004 have none (values change with the operating condition). So the feature set must be chosen once for all nodes. DECISION OPEN (before Step 2). (4) Test full life (observed + RUL) is similar to train life in every subset (medians 199 vs 199, 204 vs 199, 222.5 vs 220.5, 235 vs 234). (5) Shortest test observation is 31 / 21 / 38 / 19 cycles for FD001 to FD004, below the planned 80-cycle window; shorter-than-window test engines need a policy (pad, shorter window, or exclude). DECISION OPEN (sub-step 1d). (6) Train engine life ranges from 128 to 543 cycles, so uncapped RUL labels span a wide range; capping RUL is a choice to make explicitly (sub-step 1c). (7) No duplicate (unit, cycle) rows, no missing values. Row and engine counts match the usual published numbers. The fault modes (1 or 2) cannot be checked from the files.

- 2026-11-08: `data/README.md` extended with three sections: engine identity key (subset, split, unit; unit numbers restart in every file, so engines differ across files), node framing (each node = one car company holding all cycles of its own engines; no engine on two nodes), and the FD002/FD004 regime-switching observation (seen on the first two rows of FD002 unit 1 only; frequency across all engines not yet measured). PROPOSED, NOT CONFIRMED: a node-level data-quality gate: rule-based checks run by each node on its own data (missing values, duplicates, cycle gaps, stuck sensor, spikes, drift), producing a quarantine list of (subset, split, unit, rule, evidence) with raw files never edited and test engines never quarantined; plus data-level fault injectors (stuck sensor, spike, drift, missing values) so the gate can be scored against known ground truth. Suggested order: report-only checks as a small sub-step 1f, injectors in Step 4, quarantine action together with the layer in Step 7. Needs the owner's decision before it enters section 6. Next: decide on the gate, then 1c (RUL labels).

- 2026-11-08: Owner decision: stay on the aim (federated system first, monitoring and control layer on top). The node-level data-quality gate is deferred, not adopted; the proposal in the previous entry stays as a note only. Question checked: does NASA C-MAPSS already contain data that would degrade a node? The audit shows no missing values, no duplicate rows and contiguous cycles; NASA's readme describes simulated data with sensor noise. Not screened yet for spikes, stuck sensors or odd engines (no such screen has been run). Working assumption: C-MAPSS is clean, so the faults for Steps 4 to 8 are injected (known cause, scoreable), and clean runs serve as the false-flag control. SCANIA (real) has natural but small missingness (the arXiv version of the dataset paper reports under 1 percent per column) and can serve as the realism check, without labelled causes. No third dataset needed. Next: 1c (RUL labels).

- 2026-11-08: Data-understanding step added before 1c (owner wants to see which data goes into the model). Files written, NOT yet run on the real data: `src/loader/explore.py` (read-only; prints numbers and writes CSV tables and PNG plots to `results/data_understanding/`, git-ignored), `tests/test_explore.py` (7 toy tests, need no matplotlib, run in CI), and `pyproject.toml` got an optional extra `analysis = ["matplotlib>=3.8"]`. Tested only on synthetic C-MAPSS-shaped files in a sandbox (7 tests passed; full script ran and produced all tables and plots), so real-data behaviour is unverified. Contents: node sizes and sliding-window counts (L=30 and 80), operating-condition switching rate per engine, per-condition normalisation (exploratory only; the real normaliser is built in 1d), Spearman correlation of each sensor with capped RUL (cap 125, exploratory), sensor-versus-cycles-before-failure plots per subset, and a train-versus-test early-life KS comparison. Plots and tables are not to be committed (NASA terms unclear). To run: `pip install -e ".[dev,analysis]"`, `PYTHONPATH=src python -m loader.explore`, then regenerate `requirements-lock.txt`. Next: owner runs it and reads the output; use it to settle the open decisions (feature set, normalisation, window length, RUL cap, short test engines), then 1c.

- 2026-11-08: Update to `src/loader/explore.py` after the owner pointed out that the sensor-versus-time plots did not say which engine a line belongs to. Degradation plots now draw the all-engine median and 10-90% band in grey and black, plus 5 single engines as coloured lines named by unit number in a legend (engines picked evenly over the unit ids; the printed output lists them). New one-engine plots `<subset>_unit<N>_sensors.png` show every sensor over one engine's life (default unit 1; choose others with `--units 5 40`). New `engine_lengths.csv` lists every engine (subset, split, unit, cycles). Added one toy test (8 tests now). Still tested on synthetic data only; not yet run on the real files.

- 2026-11-08: Plot fix in `src/loader/explore.py` after the owner flagged the combined plot's x-axis. Problems: the axis was inverted (250 on the left, 0 on the right), and tick labels showed on only one panel because shared axes hid them. Now the degradation plot's x-axis is cycles relative to failure, running from -250 to 0 left to right (0 = failure, at the right edge), with tick labels on every panel; the one-engine plots also show tick labels on every panel. Engines are clipped at 250 cycles before failure, so the early life of the longest-lived engines (up to 543 cycles) is not shown. Checked on synthetic data only.

- 2026-11-08: Owner decision on plot convention: the x-axis starts at cycle 1 on the left. `src/loader/explore.py` degradation plots now use cycle number as x (default); each engine's line ends at its own failure cycle, marked with a dot. The grey band and black median cover all engines still running at that cycle, shown only where at least 10 engines remain (so the right end of the band is cut where few long-lived engines are left). The relative-to-failure view (-250 to 0) is kept as an option: `--aligned` also writes `<subset>_degradation_aligned.png`. Added a toy test for the band rule (9 tests now). Checked on synthetic data only, not yet on the real files. Note for reading the plots: aligned by cycle number, engines that fail at different cycles blur the degradation trend; the aligned view shows the trend more cleanly.

- 2026-11-08: Real-data observations recorded. The owner ran `explore.py` and shared the four degradation plots (FD001 to FD004). Added section 5a to this file (observations O1 to O8, implications for federated training generation and for control-layer testing, open checks) and a per-sensor table plus notes to `data/README.md`. Key points: nine sensors rise toward failure in all subsets (2, 3, 4, 8, 9, 11, 13, 14, 17); five sensors (7, 12, 15, 20, 21) split in direction between engines in FD003 and FD004, so pooled correlation hides them (do not select features by pooled r); sensors 1, 5, 18, 19 are constant everywhere and 6, 10, 16 are discrete and leave out; working feature set is the 14 sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21 (proposed, not final). The r values were read by Claude from the PNGs and the anomalies in FD003 unit 75 and FD004 unit 1 are unconfirmed: verify against `results/data_understanding/sensor_vs_rul_spearman.csv` and the raw rows. Next: the open checks in section 5a, then 1c (RUL labels) and 1d (windowing, normalisation, window length, short test engines).

- 2026-11-08: Open check (c) of section 5a built, NOT yet run on the real data: `src/loader/explore.py` now also prints a table, per sensor and subset, of how many engines rise, fall or stay flat from early to late life (mean of the last 30 cycles minus mean of the first 30, in per-condition z-units; threshold 0.5), writes `engine_trend_counts.csv`, and draws `engine_trend_hist.png` (one histogram per subset and sensor 7, 11, 12, 15, 20, 21; two humps would mean two groups of engines). Purpose: test the O2 hypothesis (two engine groups in FD003 and FD004) on all engines instead of 5 sampled ones. Reading guide: sensor 11 should be almost all "rising" in every subset; sensors 7, 12, 15, 20, 21 should be almost one-directional in FD001 and FD002, and split in FD003 and FD004 if O2 holds. The 0.5 threshold is arbitrary; check the histograms before trusting the counts. Tested on synthetic data only (10 toy tests pass). Next: owner re-runs `PYTHONPATH=src python -m loader.explore` and shares the new table and histogram; then record the outcome in section 5a (confirm or reject O2).
