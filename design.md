# Design: Human-approved monitoring layer for federated fleet predictive maintenance

Last updated: 2026-11-08. Status: planning; Step 0 (repo skeleton) done, no project code yet.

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

**Step status:** Step 0 done (2026-11-08). Steps 1 to 11 not started.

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
