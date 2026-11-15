"""Engine-level fault injectors for Gate 1 (they plug into `loader.extract.extract_node(injector=...)`).

Each factory returns an injector `(table, eligible_units, rng) -> (new_table, truth)`:
  * it changes raw sensor values (or the RUL label) of a random `share` of the eligible engines;
  * magnitudes are in units of the sensor's per-condition standard deviation (clean table), so they
    mean the same in single-condition and six-condition nodes;
  * `truth` has one row per fault: unit, family, sensor ("label" for label faults), start_cycle, strength;
  * everything is reproducible from the rng (the extraction seeds it).

Families: stuck, jump, out_of_range, label_noise are the GROSS families the Gate 1 rules R1, R2, R3
and R7 were written for; offset_step and gain_error are HELD-OUT families (in-range changes; the
rules were not written for them), see design.md refinement o. Not built yet: benign new regime
(real engines of another subset with correct labels), which needs a donor node.
These are synthetic faults on simulated engines: they say how the gate behaves on faults we chose,
not how it behaves on real vehicles.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from loader.extract import TRUTH_COLUMNS, Injector


def _truth(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=TRUTH_COLUMNS)


def _pick(eligible, share: float, rng: np.random.Generator) -> np.ndarray:
    eligible = np.asarray(eligible)
    n = min(len(eligible), max(1, int(round(share * len(eligible)))))
    return np.sort(rng.choice(eligible, size=n, replace=False))


def _cond_std(table: pd.DataFrame, sensor: str) -> np.ndarray:
    return table["condition"].map(table.groupby("condition")[sensor].std(ddof=0)).to_numpy()


def _cond_median(table: pd.DataFrame, sensor: str) -> np.ndarray:
    return table["condition"].map(table.groupby("condition")[sensor].median()).to_numpy()


def _engine_rows(out: pd.DataFrame, u: int) -> np.ndarray:
    """Row positions of one engine, in cycle order (the table is sorted by unit and cycle)."""
    return np.flatnonzero(out["unit"].to_numpy() == u)


def stuck(sensors: Sequence[str], share: float = 0.3, start_frac: float = 0.5) -> Injector:
    """From `start_frac` of an engine's life on, one sensor repeats its value at that cycle."""

    def inject(table, eligible, rng):
        out, truth = table.copy(), []
        for u in _pick(eligible, share, rng):
            s = str(rng.choice(list(sensors)))
            idx = _engine_rows(out, u)
            start = min(int(len(idx) * start_frac), len(idx) - 1)
            col = out[s].to_numpy(dtype=float, copy=True)
            col[idx[start:]] = col[idx[start]]
            out[s] = col
            truth.append({"unit": int(u), "family": "stuck", "sensor": s,
                          "start_cycle": int(out["cycle"].to_numpy()[idx[start]]),
                          "strength": float(len(idx) - start)})
        return out, _truth(truth)

    return inject


def jump(sensors: Sequence[str], share: float = 0.3, magnitude: float = 8.0, n_spikes: int = 1) -> Injector:
    """`n_spikes` single-cycle spikes of +-magnitude standard deviations on one sensor."""

    def inject(table, eligible, rng):
        out, truth = table.copy(), []
        for u in _pick(eligible, share, rng):
            s = str(rng.choice(list(sensors)))
            idx = _engine_rows(out, u)
            sd = _cond_std(out, s)
            col = out[s].to_numpy(dtype=float, copy=True)
            k = min(n_spikes, max(1, len(idx) - 10))
            cyc = np.sort(rng.choice(np.arange(5, len(idx) - 5), size=k, replace=False))
            sign = rng.choice([-1.0, 1.0], size=k)
            col[idx[cyc]] += sign * magnitude * sd[idx[cyc]]
            out[s] = col
            truth.append({"unit": int(u), "family": "jump", "sensor": s,
                          "start_cycle": int(out["cycle"].to_numpy()[idx[cyc[0]]]), "strength": float(magnitude)})
        return out, _truth(truth)

    return inject


def out_of_range(sensors: Sequence[str], share: float = 0.3, magnitude: float = 10.0, length: int = 15) -> Injector:
    """A stretch of `length` cycles with the sensor shifted by `magnitude` standard deviations."""

    def inject(table, eligible, rng):
        out, truth = table.copy(), []
        for u in _pick(eligible, share, rng):
            s = str(rng.choice(list(sensors)))
            idx = _engine_rows(out, u)
            sd = _cond_std(out, s)
            col = out[s].to_numpy(dtype=float, copy=True)
            n = min(length, max(1, len(idx) - 10))
            start = int(rng.integers(5, max(6, len(idx) - n - 4)))
            sel = idx[start:start + n]
            col[sel] += magnitude * sd[sel]
            out[s] = col
            truth.append({"unit": int(u), "family": "out_of_range", "sensor": s,
                          "start_cycle": int(out["cycle"].to_numpy()[idx[start]]), "strength": float(magnitude)})
        return out, _truth(truth)

    return inject


def offset_step(sensors: Sequence[str], share: float = 0.3, size: float = 3.0, start_frac: float = 0.3) -> Injector:
    """HELD-OUT family: from `start_frac` of an engine's life on, one sensor is shifted by `size` standard deviations."""

    def inject(table, eligible, rng):
        out, truth = table.copy(), []
        for u in _pick(eligible, share, rng):
            s = str(rng.choice(list(sensors)))
            idx = _engine_rows(out, u)
            sd = _cond_std(out, s)
            col = out[s].to_numpy(dtype=float, copy=True)
            start = min(int(len(idx) * start_frac), len(idx) - 1)
            sel = idx[start:]
            col[sel] += size * sd[sel]
            out[s] = col
            truth.append({"unit": int(u), "family": "offset_step", "sensor": s,
                          "start_cycle": int(out["cycle"].to_numpy()[idx[start]]), "strength": float(size)})
        return out, _truth(truth)

    return inject


def gain_error(sensors: Sequence[str], share: float = 0.3, gain: float = 1.5) -> Injector:
    """HELD-OUT family: over the whole engine life one sensor's deviation from its per-condition median is multiplied by `gain`."""

    def inject(table, eligible, rng):
        out, truth = table.copy(), []
        for u in _pick(eligible, share, rng):
            s = str(rng.choice(list(sensors)))
            idx = _engine_rows(out, u)
            med = _cond_median(out, s)
            col = out[s].to_numpy(dtype=float, copy=True)
            col[idx] = med[idx] + gain * (col[idx] - med[idx])
            out[s] = col
            truth.append({"unit": int(u), "family": "gain_error", "sensor": s,
                          "start_cycle": int(out["cycle"].to_numpy()[idx[0]]), "strength": float(gain)})
        return out, _truth(truth)

    return inject


def label_noise(share: float = 0.3, magnitude: float = 10.0, mode: str = "shift") -> Injector:
    """RUL label faults. mode "shift": the whole engine's label is moved by +-magnitude cycles;
    mode "noise": every cycle's label gets Gaussian noise with standard deviation `magnitude`."""
    if mode not in ("shift", "noise"):
        raise ValueError("mode must be 'shift' or 'noise'")

    def inject(table, eligible, rng):
        out, truth = table.copy(), []
        rul = out["rul"].to_numpy(copy=True)
        for u in _pick(eligible, share, rng):
            idx = _engine_rows(out, u)
            if mode == "shift":
                rul[idx] = rul[idx] + int(rng.choice([-1, 1]) * round(magnitude))
            else:
                rul[idx] = rul[idx] + np.rint(rng.normal(0.0, magnitude, size=len(idx))).astype(rul.dtype)
            truth.append({"unit": int(u), "family": f"label_{mode}", "sensor": "label",
                          "start_cycle": int(out["cycle"].to_numpy()[idx[0]]), "strength": float(magnitude)})
        out["rul"] = rul
        return out, _truth(truth)

    return inject


def compose(*injectors: Injector) -> Injector:
    """Apply several injectors one after the other (each picks its own engines); truth rows are concatenated."""

    def inject(table, eligible, rng):
        out, parts = table, []
        for f in injectors:
            out, t = f(out, eligible, rng)
            parts.append(t)
        return out, pd.concat(parts, ignore_index=True) if parts else _truth([])

    return inject
