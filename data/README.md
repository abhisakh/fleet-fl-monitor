# Data sources

Raw data is not committed to git. Put downloads under `data/raw/` (ignored by git).

## NASA C-MAPSS (simulated turbofan engines)
- Catalog page: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- Four subsets, FD001 to FD004, with different operating conditions and fault modes. Used as four federated nodes.
- Cite: Saxena et al., PHM08, 2008 (see `design.md`, reference [5]).
- Download (zip with FD001 to FD004): https://data.nasa.gov/docs/legacy/CMAPSSData.zip (link from the catalog record, checked 2026-11-08). Save and unzip to `data/raw/cmapss/`.
- Terms, as far as checked on 2026-11-08: the data.gov catalog record lists public access and "No license information was provided". So no explicit licence was found. Do not redistribute the data or derived datasets; keep it out of git. Cite the source. Re-check if the repository ever becomes public with data in it. (Not legal advice.)
- Known errors in NASA's own `readme.txt` (checked against the files on 2026-11-08): it gives FD004 as 248 train and 249 test engines, but the files have 249 train (last unit 249) and 248 test (last unit 248). It also says "sensor measurement 26" for the last column; the files have 21 sensors (26 columns in total: unit, cycle, 3 settings, 21 sensors). Trust the files and the loader tests, not the readme.
- Engine counts checked against the last line of each file (last unit number; units are contiguous per the loader tests), 2026-11-08: FD001 100 train / 100 test, FD002 260 / 259, FD003 100 / 100, FD004 249 / 248. All match the readme except FD004 (swapped). The number of RUL values equals the number of test engines in all four subsets (loader test). Not yet checked against the readme: the stated number of operating conditions (1 or 6) and fault modes.
- Do not confuse with N-CMAPSS (a different dataset, listed as CC0 in its paper) or with the "C-MAPSS Aircraft Engine Simulator" record (the simulator, which the catalog describes as unavailable for download).

## SCANIA Component X (real trucks)
- Record: https://doi.org/10.5878/bnh5-ka77 (use version 3)
- Licence: CC BY 4.0 (credit the creators). Cite the dataset and the Scientific Data paper (references [6] and [1]).
- Large download (about 1.5 GiB); load in chunks.
- Variables are anonymized. Read the data article's documentation first to confirm the prediction task before designing the CNN input.

## Rules
- Never commit raw or processed data.
- Never redistribute derived datasets until the licence terms are checked.

## Engine identity and node assignment (checked against the files, 2026-11-08)
- Each file (FD001 to FD004) is its own simulated fleet of engines of the same type (NASA `readme.txt`). The unit number (column 1) restarts at 1 in every file, so "engine 1" in FD001 and "engine 1" in FD002 are different engines. Train unit 1 and test unit 1 within one subset are also different engines.
- Example, first row of unit 1: FD001 has settings -0.0007 and -0.0004 and sensor 1 = 518.67; FD002 has settings 34.9983 and 0.8400 and sensor 1 = 449.44.
- **Key rule:** identify an engine by (subset, split, unit), never by the unit number alone.
- **Node framing:** each node is one car company that collected data from its own vehicles. A node holds all engines of one subset (or a group of that subset's engines if a subset is split further). All cycles of an engine stay on the same node; no engine appears on two nodes.
- Windows are built inside one engine only: a window never mixes cycles from two engines. The engine number and cycle number are used for grouping and ordering, not as model inputs (cycle number as an input is an ablation to test later).

## Operating conditions change from cycle to cycle in FD002 and FD004
- In FD002, unit 1 has setting 1 = 34.9983 at cycle 1 and 41.9982 at cycle 2, and the sensors jump with it (sensor 2: 555.32 to 549.90). In FD001 the settings stay near zero. So within one engine the operating regime can change every cycle in the six-condition subsets.
- Checked only on the first two rows of FD002 unit 1. Not yet measured: how often the regime changes across all engines.
- Consequences (proposed, to confirm in sub-step 1d): normalize per operating condition for FD002 and FD004; a window mixes several regimes; feeding the operating settings to the model is an ablation to test later.

## Raw data is read-only
- Never edit or delete raw files. Any exclusion of data from training (quarantine, if adopted) is recorded as a list of (subset, split, unit, rule, evidence) outside `data/raw/`, with no raw values copied.

## Observations from the degradation plots (2026-11-08)

Source and limits: the owner's plots from `src/loader/explore.py` (per-condition z-score, x = cycle number, 5 sampled engines per subset). The r values below were read from the plot titles by Claude, not recomputed: confirm against `results/data_understanding/sensor_vs_rul_spearman.csv`. r is the pooled Spearman correlation of a sensor with RUL capped at 125; negative means the sensor rises toward failure, positive means it falls. "const" means constant (the plot title says so). Sensor names (T24, T30, T50, Nf, ...) come from published descriptions of C-MAPSS (for example arXiv:2401.16462, Table 2); check them against the PHM08 paper in `data/raw/cmapss/`.

| Sensor | FD001 | FD002 | FD003 | FD004 | Note |
|---|---|---|---|---|---|
| 1 | const | const | const | -0.00 | constant; rounding noise only (T2, fan inlet temperature) |
| 2 | -0.63 | -0.59 | -0.64 | -0.54 | rises in all subsets (T24) |
| 3 | -0.61 | -0.58 | -0.65 | -0.61 | rises in all subsets (T30) |
| 4 | -0.70 | -0.68 | -0.71 | -0.67 | rises in all subsets (T50) |
| 5 | const | 0.00 | const | const | constant |
| 6 | -0.12 | -0.36 | -0.18 | -0.20 | few discrete levels; erratic after z-score; leave out |
| 7 | +0.68 | +0.48 | -0.04 | -0.11 | direction splits by engine in FD003/FD004 |
| 8 | -0.57 | -0.38 | -0.71 | -0.53 | rises in all subsets |
| 9 | -0.33 | -0.29 | -0.57 | -0.52 | rises in all subsets |
| 10 | const | +0.07 | -0.45 | -0.22 | few discrete levels; leave out |
| 11 | -0.72 | -0.72 | -0.74 | -0.71 | rises in all subsets (strongest) |
| 12 | +0.70 | +0.50 | -0.05 | -0.11 | direction splits by engine in FD003/FD004 |
| 13 | -0.57 | -0.38 | -0.72 | -0.53 | rises; moves with sensor 8 |
| 14 | -0.21 | -0.16 | -0.47 | -0.43 | rises; moves with sensor 9 |
| 15 | -0.67 | -0.67 | -0.08 | -0.12 | direction splits by engine in FD003/FD004 |
| 16 | const | -0.20 | const | -0.11 | few discrete levels; leave out |
| 17 | -0.64 | -0.60 | -0.68 | -0.63 | rises in all subsets |
| 18 | const | const | const | const | constant |
| 19 | const | const | const | const | constant |
| 20 | +0.66 | +0.45 | +0.08 | +0.06 | direction splits by engine in FD003/FD004 |
| 21 | +0.66 | +0.45 | +0.08 | +0.07 | direction splits by engine in FD003/FD004 |

Working feature set (proposed, not final): sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21. One shared set for all nodes.

What to keep in mind when generating the federated training and the control-layer tests:
- **Do not choose features by pooled r.** In FD003 and FD004, sensors 7, 12, 15, 20, 21 look uninformative (r near 0) because engines move in opposite directions on them. Reading, not verified: the two behaviours are the two fault modes (HPC and fan degradation). Only 5 engines per subset were inspected.
- **Drop constant columns before normalising,** otherwise z-scoring leaves 1e-14 to 1e-18 rounding noise (visible on sensors 1, 5, 16 in the plots).
- **Engines differ inside one node.** Different initial wear (NASA readme) gives different early-life levels and degradation speeds. Example: FD001 unit 51 rises far more than units 1, 75, 100 on sensors 8, 9, 13, 14. This is normal variation, not a fault.
- **The all-engine median flattens late** (survivor bias: only slow-degrading engines remain). Use `--aligned` plots to judge trends.
- **Possible natural anomalies, UNCONFIRMED:** FD003 unit 75 (one-cycle drop to about -6 near cycle 45 in sensors 8 and 13) and FD004 unit 1 (early downward spikes in sensors 8 and 13). Raw rows not inspected. Sensors 8 and 13 are physical and corrected fan speed, so likely one event seen twice. Check the raw rows before calling the data "clean".
- **Injected sensor drift on a trending sensor looks like real wear.** Record sensor, size and start round of every injected fault as ground truth.

Checks still to do: raw rows around the possible anomalies; distinct values per operating condition for sensors 5, 6, 10, 16; per-engine rising versus falling counts per sensor and subset.

## Per-engine trends, node sizes and checks (owner's run of `explore.py`, 2026-11-08)

Correction to the table above: its notes such as "rises in all subsets" describe the pooled correlation. Per engine, only sensors 2, 3, 4, 11 and 17 rise for every engine in every subset. Sensors 8 and 13 rise for most engines. Sensors 9 and 14 are mixed. The counts below come from the printed table of the run (not read from a plot).

Counts are engines that rise / fall / stay flat from early to late life (mean of the first 30 cycles versus mean of the last 30 cycles, per-condition z-units, threshold 0.5), training engines only:

| Sensor | FD001 (100) | FD002 (260) | FD003 (100) | FD004 (249) |
|---|---|---|---|---|
| 1 | 0/0/100 | 0/0/260 | 0/0/100 | 0/0/249 |
| 2 | 100/0/0 | 260/0/0 | 100/0/0 | 249/0/0 |
| 3 | 100/0/0 | 260/0/0 | 100/0/0 | 249/0/0 |
| 4 | 100/0/0 | 260/0/0 | 100/0/0 | 249/0/0 |
| 5 | 0/0/100 | 0/0/260 | 0/0/100 | 0/0/249 |
| 6 | 22/0/78 | 239/0/21 | 1/9/90 | 6/20/223 |
| 7 | 0/100/0 | 0/259/1 | 44/36/20 | 101/57/91 |
| 8 | 94/0/6 | 203/0/57 | 91/0/9 | 186/5/58 |
| 9 | 57/7/36 | 148/24/88 | 74/9/17 | 187/14/48 |
| 10 | 0/0/100 | 27/29/204 | 44/0/56 | 101/1/147 |
| 11 | 100/0/0 | 260/0/0 | 100/0/0 | 249/0/0 |
| 12 | 0/100/0 | 0/260/0 | 44/28/28 | 101/54/94 |
| 13 | 96/0/4 | 203/0/57 | 91/0/9 | 188/6/55 |
| 14 | 50/24/26 | 131/61/68 | 70/15/15 | 177/31/41 |
| 15 | 100/0/0 | 260/0/0 | 56/44/0 | 148/101/0 |
| 16 | 0/0/100 | 25/0/235 | 0/0/100 | 32/0/217 |
| 17 | 100/0/0 | 260/0/0 | 100/0/0 | 249/0/0 |
| 18 | 0/0/100 | 0/0/260 | 0/0/100 | 0/0/249 |
| 19 | 0/0/100 | 0/0/260 | 0/0/100 | 0/0/249 |
| 20 | 0/100/0 | 0/259/1 | 44/56/0 | 101/148/0 |
| 21 | 0/100/0 | 0/260/0 | 44/56/0 | 101/148/0 |

What the counts show:
- **Two engine groups in FD003 and FD004.** Sensors 7, 10, 12, 20, 21 have the same group size (44 rising in FD003, 101 in FD004), and sensor 15 is the mirror image (56 and 148 rising). FD003 splits 44 / 56 and FD004 splits 101 / 148 engines. Reading, not verified: the groups are the two fault modes (HPC and fan degradation), and the larger group behaves like FD001 (single HPC fault mode). Not verified: that the same engines form the group on every sensor, since only the counts agree. Group labels are not in the data. A label derived from late-life trends uses future information: use it for analysis only, never as a model input.
- **FD001 and FD002 are one-directional** on sensors 7, 12, 15, 20, 21 (every engine moves the same way).
- **Sensor 6** rises for 239 of 260 FD002 engines and **sensor 10** marks the group in FD003/FD004. Both stay out of the working set for now; test adding them as ablations.

Node sizes (sliding windows, stride 1; test engines shorter than the window need a padding rule):

| Subset | Train engines | Train rows | Test engines | Test rows | Train windows L=30 | Test engines shorter than 30 | Train windows L=80 | Test engines shorter than 80 |
|---|---|---|---|---|---|---|---|---|
| FD001 | 100 | 20,631 | 100 | 13,096 | 17,731 | 0 | 12,731 | 23 |
| FD002 | 260 | 53,759 | 259 | 33,991 | 46,219 | 6 | 33,219 | 71 |
| FD003 | 100 | 24,720 | 100 | 16,596 | 21,820 | 0 | 16,820 | 14 |
| FD004 | 249 | 61,249 | 248 | 41,214 | 54,028 | 11 | 41,578 | 42 |

With L=30, 17 of 707 test engines are too short; with L=80 it is 150 of 707 (21 percent). Decision for sub-step 1d.

Operating conditions: FD002 and FD004 have 6 conditions, and the condition changes in 74 to 91 percent of consecutive cycles (median 82.5 and 82.4 percent). Reading: the condition is drawn at random each cycle (the expected rate for independent draws with the audited condition shares is about 82.5 percent). Every test row's condition was seen in training (0 unseen rows).

Train versus test, first 30 cycles: KS statistic at most 0.12 for every sensor (largest FD003 sensor 9, 0.12; sensor 14, 0.10). No sign of a train-test shift in the healthy phase.

Pooled correlation check: the printed Spearman table equals the values read from the plot titles in the table above (checked 2026-11-08).
