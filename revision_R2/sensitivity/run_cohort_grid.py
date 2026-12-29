#!/usr/bin/env python3
"""Checkpointed Comment 5 empirical grid using the archived final estimators.

One EHG recording or EEG EDF is processed at a time. Source data are read only.
The final EEG event inventory and original pooled endpoints define its cohort.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STAGE = HERE / "NNDR_R2_Revision_Stage1"
SRC = STAGE / "source" / "empirical"
EHG_ROOT = Path(os.environ.get("NNDR_EHG_ROOT", "data/ehg")).expanduser().resolve()
EEG_ROOT = Path(os.environ.get("NNDR_EEG_ROOT", "data/eeg")).expanduser().resolve()
EHG_FINAL = Path(os.environ.get("NNDR_EHG_FINAL", str(EHG_ROOT / "ehg_final_outputs"))).expanduser().resolve()
EEG_FINAL = Path(os.environ.get("NNDR_EEG_FINAL", str(EEG_ROOT / "NNDR_Pooled_Seizure_Manuscript_Style_v2" / "data"))).expanduser().resolve()
EEG_POOLED = Path(os.environ.get("NNDR_EEG_POOLED", str(EEG_ROOT / "NNDR_Pooled_Seizure_Output" / "pooled_all_event_windows.csv"))).expanduser().resolve()
CONFIG = json.loads((HERE / "comment5_config.json").read_text())
RIDGES = tuple(CONFIG["ridge_relative_grid"])
SHRINK = {dataset: tuple(CONFIG[dataset]["shrinkage_grid"])
          for dataset in ("EHG", "EEG")}
BASE_SHRINK = {dataset: CONFIG[dataset]["baseline_shrinkage"]
               for dataset in ("EHG", "EEG")}
BASE_RIDGE = CONFIG["EHG"]["baseline_relative_ridge"]
if BASE_RIDGE != CONFIG["EEG"]["baseline_relative_ridge"]:
    raise RuntimeError("The two baseline ridge levels differ; update the runner")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ehg = load_module("ehg_final", SRC / "01_uterine_ehg" / "scripts" / "ehg_final_v2_full_cohort.py")
eeg = load_module("eeg_final", SRC / "02_seizure_eeg" / "scripts" / "nndr_seizure_stage6_cohort.py")


def factors(G: np.ndarray, dt: float):
    """Independent K and Kc from the multiplier gap and principal log rates."""
    out = dict(K=np.nan, Kc=np.nan, rate_splitting=np.nan,
               spectral_type="undefined", factor_status="undefined")
    if not np.all(np.isfinite(G)):
        out["factor_status"] = "nonfinite_reduced_map"
        return out
    ev = np.linalg.eigvals(G)
    rho = float(np.max(abs(ev)))
    complex_pair = bool(np.max(abs(ev.imag)) > 1e-9 * max(1.0, rho))
    out["spectral_type"] = "complex_pair" if complex_pair else "real_pair"
    gap = float(abs(ev[0] - ev[1]))
    if gap <= 1e-8 * max(1.0, rho):
        out["factor_status"] = "near_degenerate_eigenvalues"
        return out
    if np.min(abs(ev)) <= 1e-12:
        out["factor_status"] = "singular_reduced_map"
        return out
    if not complex_pair and np.min(ev.real) <= 0:
        out["factor_status"] = "negative_real_multiplier"
        return out
    rates = np.log(ev) / dt
    if np.max(rates.real) >= 0:
        out["factor_status"] = "nondecaying_rates"
        return out
    if complex_pair:
        gamma = float(-np.mean(rates.real))
        omega = float(np.max(abs(rates.imag)))
        beta = omega / gamma
        kc = np.sqrt(np.hypot(1.0, beta) + 1.0) / beta
    else:
        dec = sorted(-rates.real)
        g1, g2 = map(float, dec)
        kc = np.sqrt(2.0 * np.sqrt(g1 * g2)) / abs(np.sqrt(g2) - np.sqrt(g1))
    dep = eeg.departure(G)
    K = dep / gap
    out.update(K=float(K), Kc=float(kc), rate_splitting=float(abs(rates[0]-rates[1])),
               factor_status="ok" if np.isfinite(K) and np.isfinite(kc) and K > 0 and kc > 0 else "zero_or_nonfinite_factor")
    return out


def fit_window(dataset: str, window: np.ndarray, wi: int, ridge: float, alpha: float):
    if dataset == "EHG":
        ehg.RIDGE_REL = ridge
        ehg.SHRINK_ALPHA = alpha
        F, fit = ehg.fit_map(window)
        fit_status = fit["fit_status"]
        tol = ehg.STABLE_TOL
        dt = 1.0 / ehg.FS_ANALYSIS
    else:
        eeg.V4_RIDGE_REL = ridge
        eeg.V4_SHRINK_ALPHA = alpha
        F = eeg.fit_v4_full_window(window)
        fit_status = "ok"
        tol = eeg.TOL
        dt = 1.0 / eeg.FS
    rhoF = float(np.max(abs(np.linalg.eigvals(F)))) if F is not None else np.nan
    for method in ("M2", "M3"):
        row = dict(ridge_rel=ridge, shrinkage=alpha, method=method,
                   rho_full=rhoF, rho_reduced=np.nan, R_A=np.nan,
                   K=np.nan, Kc=np.nan, rate_splitting=np.nan,
                   spectral_type="undefined", factor_status="undefined",
                   fit_status=fit_status, ratio_status=fit_status,
                   full_stable=bool(np.isfinite(rhoF) and rhoF < 1.0 - tol),
                   reduced_stable=False, identity_abs_error=np.nan)
        if F is None:
            yield row
            continue
        if dataset == "EHG":
            Q, _ = (ehg.m2_plane(F, ehg.SEED + wi) if method == "M2"
                    else ehg.m3_plane(F, ehg.SEED + wi + 100000))
        else:
            Q, _ = eeg.method2(F) if method == "M2" else eeg.method3(F)
        if Q is None:
            row["ratio_status"] = "plane_rejected"
            yield row
            continue
        G = Q.T @ F @ Q
        if dataset == "EHG":
            d = ehg.thresholds(G, dt)
            ra, status, rhoG = d["RA"], d["RA_status"], d["rhoGamma"]
        else:
            d = eeg.ratio_metrics(G, dt)
            ra, status, rhoG = d["R_A"], d["reason"] or "ok", d["rho_G"]
        row.update(rho_reduced=float(rhoG), reduced_stable=bool(rhoG < 1.0 - tol),
                   ratio_status=status)
        # EHG's archived RA is gated by the reduced principal-log test;
        # its full-operator stability flag is reported separately. The EEG
        # pooled source also requires full-operator stability.
        source_gate = row["reduced_stable"] and (dataset == "EHG" or row["full_stable"])
        if status == "ok" and source_gate and np.isfinite(ra):
            row["R_A"] = float(ra)
            row.update(factors(G, dt))
            if row["factor_status"] == "ok":
                error = abs(row["R_A"] - row["K"] / row["Kc"])
                row["identity_abs_error"] = float(error)
                if not np.isclose(row["R_A"], row["K"] / row["Kc"], rtol=1e-6, atol=1e-8):
                    raise RuntimeError(f"Factor identity failed: {dataset} window {wi}, {method}")
        elif status == "ok" and dataset == "EEG" and not row["full_stable"]:
            row["ratio_status"] = "full_operator_unstable"
        yield row


def ehg_units():
    manifest = pd.read_csv(EHG_FINAL / "dataset_manifest.csv")
    stems = sorted(manifest["record"].unique())
    if len(stems) != 123:
        raise RuntimeError(f"Expected 123 EHG recordings, got {len(stems)}")
    return stems


def eeg_units():
    inc = pd.read_csv(EEG_FINAL / "cohort_inclusion_exclusion.csv")
    events = inc[(inc.level == "event") & (inc.included_primary == True)].copy()
    if len(events) != 182 or events.recording.nunique() != 135:
        raise RuntimeError("Final EEG event inventory does not match 182/135")
    pooled = pd.read_csv(EEG_POOLED)
    pooled = pooled[pooled.event_id.isin(events.event_id)].copy()
    if len(pooled) != 22878 or pooled.event_id.nunique() != 182:
        raise RuntimeError(f"Final EEG pooled row count differs: {len(pooled)}")
    return events, pooled


def process_ehg(stem: str, output: Path):
    ehg.DATA_DIR = EHG_ROOT
    source = pd.read_csv(EHG_FINAL / "records" / stem / "windows.csv")
    data = ehg.read_ehg(stem, representative=False)
    X, t, env = data["X"], data["time"], data["env"]
    win = int(round(ehg.WIN_SEC * ehg.FS_ANALYSIS))
    step = int(round(ehg.STEP_SEC * ehg.FS_ANALYSIS))
    starts = list(range(0, len(X) - win + 1, step))
    ends = t[np.array(starts) + win - 1] + 1.0 / ehg.FS_ANALYSIS
    activity = ehg.smooth_activity_on_windows(env, t, ends)
    if len(source) != 2 * len(starts):
        raise RuntimeError(f"{stem}: baseline window count mismatch")
    q50, q80 = np.quantile(activity, [ehg.BASE_Q, ehg.HIGH_Q])
    rows = []
    for wi, start in enumerate(starts):
        phase = "baseline" if activity[wi] <= q50 else "high" if activity[wi] >= q80 else "other"
        window = X[start:start + win]
        for ridge in RIDGES:
            for alpha in SHRINK["EHG"]:
                for row in fit_window("EHG", window, wi, ridge, alpha):
                    rows.append(dict(record=stem, person=stem.split("_")[0],
                                     window_index=wi, time_end_s=float(ends[wi]),
                                     activity=float(activity[wi]), phase=phase, **row))
    result = pd.DataFrame(rows)
    check_ehg(stem, result, source)
    result.to_csv(output, index=False, compression="gzip")
    return len(starts)


def check_ehg(stem: str, result: pd.DataFrame, source: pd.DataFrame):
    base = result[(np.isclose(result.ridge_rel, BASE_RIDGE)) &
                  (np.isclose(result.shrinkage, BASE_SHRINK["EHG"]))]
    check = base.merge(source, left_on=["time_end_s", "method"],
                       right_on=["time_end_sec", "method"], validate="one_to_one")
    if len(check) != len(source):
        raise RuntimeError(f"{stem}: baseline endpoint parity failed")
    if not np.allclose(check.activity, check.activity_at_end, rtol=1e-8, atol=1e-8):
        raise RuntimeError(f"{stem}: activity parity failed")
    if not np.array_equal(np.isfinite(check.R_A), np.isfinite(check.RA)):
        bad = check[np.isfinite(check.R_A) != np.isfinite(check.RA)]
        cols = ["time_end_s", "method", "R_A", "RA", "ratio_status", "RA_status", "rho_full", "rhoF", "rho_reduced", "rhoGamma"]
        raise RuntimeError(f"{stem}: baseline admissibility parity failed in {len(bad)} rows: "
                           + bad[cols].head(12).to_string(index=False))
    if not np.allclose(check.R_A, check.RA, rtol=2e-6, atol=1e-6, equal_nan=True):
        q = check[np.isfinite(check.R_A) & np.isfinite(check.RA)].copy()
        q["absolute_error"] = abs(q.R_A-q.RA)
        q["relative_error"] = q.absolute_error / np.maximum(abs(q.RA), 1e-12)
        bad = q[q.absolute_error > 1e-6 + 2e-6*abs(q.RA)]
        cols = ["time_end_s", "method", "R_A", "RA", "absolute_error", "relative_error", "rho_full", "rho_reduced"]
        exceptional = bad[(bad.rho_reduced > 0.9999) & (bad.relative_error < 1e-4)]
        if len(exceptional) == len(bad):
            path = HERE / "cohort_ehg_grid" / "baseline_numerical_exceptions.csv"
            note = exceptional[cols].copy()
            note.insert(0, "record", stem)
            note.to_csv(path, mode="a", index=False, header=not path.exists())
            print(f"NEAR_BOUNDARY_NUMERICAL_VARIATION {stem}: "
                  + exceptional[cols].to_string(index=False), flush=True)
        else:
            raise RuntimeError(f"{stem}: baseline R_A parity failed in {len(bad)} rows: "
                               + bad.nlargest(12, "absolute_error")[cols].to_string(index=False))


def process_eeg(recording: str, events: pd.DataFrame, pooled: pd.DataFrame, output: Path):
    edf = EEG_ROOT / str(events.patient.iloc[0]) / recording
    if not edf.exists():
        raise FileNotFoundError(edf)
    X, _ = eeg.read_eeg(edf)
    size = int(round(40.0 * eeg.FS))
    rows = []
    for event in events.itertuples(index=False):
        old = pooled[pooled.event_id == event.event_id].sort_values("tau_end_s")
        for wi, old_row in enumerate(old.itertuples(index=False)):
            tau = int(old_row.tau_end_s)
            stop = int(round((float(event.onset_s) + tau) * eeg.FS))
            if stop - size < 0 or stop > len(X):
                raise RuntimeError(f"{event.event_id}: pooled endpoint outside EDF")
            window = X[stop - size:stop]
            phase = "baseline" if -50 <= tau < 0 else "ictal_endpoint" if 0 < tau <= event.offset_s - event.onset_s else "other"
            person = "chb01" if event.patient == "chb21" else event.patient
            for ridge in RIDGES:
                for alpha in SHRINK["EEG"]:
                    for row in fit_window("EEG", window, wi, ridge, alpha):
                        rows.append(dict(record=recording, event_id=event.event_id,
                                         person=person, onset_s=float(event.onset_s),
                                         offset_s=float(event.offset_s), tau_end_s=tau,
                                         phase=phase, **row))
    result = pd.DataFrame(rows)
    check_eeg(recording, result, pooled)
    result.to_csv(output, index=False, compression="gzip")
    return int(result.event_id.nunique()), int(len(result) // 18)


def check_eeg(recording: str, result: pd.DataFrame, pooled: pd.DataFrame):
    base = result[(np.isclose(result.ridge_rel, BASE_RIDGE)) &
                  (np.isclose(result.shrinkage, BASE_SHRINK["EEG"]))]
    old = pooled[pooled.edf == recording]
    check = base.merge(old, on=["event_id", "tau_end_s"], validate="many_to_one")
    if len(check) != 2 * len(old):
        raise RuntimeError(f"{recording}: baseline endpoint parity failed")
    for method in ("M2", "M3"):
        q = check[check.method == method]
        expected = q[f"{method}_R_A"]
        if not np.array_equal(np.isfinite(q.R_A), np.isfinite(expected)):
            raise RuntimeError(f"{recording}: baseline {method} admissibility parity failed")
        if not np.allclose(q.R_A, expected, rtol=2e-6, atol=1e-8, equal_nan=True):
            raise RuntimeError(f"{recording}: baseline {method} R_A parity failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["EHG", "EEG"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="Pilot first N units only")
    args = ap.parse_args()
    outdir = HERE / ("cohort_ehg_grid" if args.dataset == "EHG" else "cohort_eeg_grid")
    outdir.mkdir(parents=True, exist_ok=True)
    config = dict(dataset=args.dataset, ridges=RIDGES, shrinkage=SHRINK[args.dataset],
                  source_ehg=str(SRC / "01_uterine_ehg"), source_eeg=str(SRC / "02_seizure_eeg"),
                  baseline_ridge=BASE_RIDGE, baseline_shrinkage=BASE_SHRINK[args.dataset],
                  rule="original estimator, full and reduced source admissibility")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifest = outdir / "run_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["fingerprint"] != fingerprint:
        raise RuntimeError("Grid configuration changed; use a new output folder")
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint, config=config), indent=2))
    if args.dataset == "EHG":
        units = ehg_units()
    else:
        events, pooled = eeg_units()
        units = sorted(events.recording.unique())
    if args.limit is not None:
        units = units[:args.limit]
    start = time.monotonic()
    with threadpool_limits(limits=1):
        for i, unit in enumerate(units, 1):
            dest = outdir / (unit.replace(".edf", "") + ".csv.gz")
            if dest.exists():
                print(f"SKIP {i}/{len(units)} {unit}", flush=True)
                continue
            tmp = dest.with_suffix(".partial.csv.gz")
            if tmp.exists():
                tmp.unlink()
            t0 = time.monotonic()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
                if args.dataset == "EHG":
                    count = process_ehg(unit, tmp)
                else:
                    count = process_eeg(unit, events[events.recording == unit], pooled, tmp)
            os.replace(tmp, dest)
            print(f"DONE {i}/{len(units)} {unit} windows/events={count} "
                  f"seconds={time.monotonic()-t0:.1f} total_seconds={time.monotonic()-start:.1f}", flush=True)
    # On macOS ru_maxrss is bytes. It is a process-wide high-water mark.
    print(f"PEAK_RSS_MB {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576:.1f}", flush=True)


if __name__ == "__main__":
    main()
