# Data sources

Raw data is not committed to git. Put downloads under `data/raw/` (ignored by git).

## NASA C-MAPSS (simulated turbofan engines)
- Catalog page: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- Four subsets, FD001 to FD004, with different operating conditions and fault modes. Used as four federated nodes.
- Cite: Saxena et al., PHM08, 2008 (see `design.md`, reference [5]).
- Download (zip with FD001 to FD004): https://data.nasa.gov/docs/legacy/CMAPSSData.zip (link from the catalog record, checked 2026-11-08). Save and unzip to `data/raw/cmapss/`.
- Terms, as far as checked on 2026-11-08: the data.gov catalog record lists public access and "No license information was provided". So no explicit licence was found. Do not redistribute the data or derived datasets; keep it out of git. Cite the source. Re-check if the repository ever becomes public with data in it. (Not legal advice.)
- Do not confuse with N-CMAPSS (a different dataset, listed as CC0 in its paper) or with the "C-MAPSS Aircraft Engine Simulator" record (the simulator, which the catalog describes as unavailable for download).

## SCANIA Component X (real trucks)
- Record: https://doi.org/10.5878/bnh5-ka77 (use version 3)
- Licence: CC BY 4.0 (credit the creators). Cite the dataset and the Scientific Data paper (references [6] and [1]).
- Large download (about 1.5 GiB); load in chunks.
- Variables are anonymized. Read the data article's documentation first to confirm the prediction task before designing the CNN input.

## Rules
- Never commit raw or processed data.
- Never redistribute derived datasets until the licence terms are checked.
