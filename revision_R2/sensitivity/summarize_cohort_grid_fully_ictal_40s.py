#!/usr/bin/env python3
"""Summarize checkpointed Comment 5 grids with people as independent units."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MARGINS = (("source", -1.0), ("joint_0", 0.0),
           ("joint_0.001", 0.001), ("joint_0.005", 0.005))
PARAMS = ["ridge_rel", "shrinkage", "method"]


def summarize_unit(g: pd.DataFrame, dataset: str):
    # One EHG recording or one EEG seizure; each has 18 method/parameter rows
    # per endpoint. The fixed gate is defined once at the strictest margin.
    idx = ["window_index"] if dataset == "EHG" else ["event_id", "tau_end_s"]
    g = g.copy()
    if dataset == "EEG":
        # The manuscript's patient contrast uses fully ictal 40-s windows.
        # An endpoint during the seizure is not sufficient if its trailing
        # window still contains pre-onset data.
        g["phase"] = np.where((g.tau_end_s >= 40) &
                              (g.tau_end_s <= g.offset_s-g.onset_s),
                              "ictal_full", g.phase)
    g["source_valid"] = np.isfinite(g.R_A)
    g["strict_valid"] = (g.source_valid & (g.rho_full < 0.995) &
                         (g.rho_reduced < 0.995))
    g["strict_factor"] = (g.strict_valid & (g.factor_status == "ok") &
                          (g.R_A > 0) & (g.K > 0) & (g.Kc > 0))
    g["fixed_ratio"] = g.groupby(idx, sort=False).strict_valid.transform("all")
    g["fixed_factor"] = g.groupby(idx, sort=False).strict_factor.transform("all")
    unit = str(g.record.iloc[0]) if dataset == "EHG" else str(g.event_id.iloc[0])
    person = str(g.person.iloc[0])
    n_expected = int(g[idx].drop_duplicates().shape[0])
    if len(g) != 18 * n_expected:
        raise RuntimeError(f"Incomplete factorial grid: {unit}")
    output = []
    for label, margin in MARGINS:
        if margin < 0:
            g["valid"] = g.source_valid
        else:
            g["valid"] = (g.source_valid & (g.rho_full < 1.0-margin) &
                          (g.rho_reduced < 1.0-margin))
        g["factor_valid"] = (g.valid & (g.factor_status == "ok") &
                             (g.R_A > 0) & (g.K > 0) & (g.Kc > 0))
        g["joint_ratio"] = g.groupby(idx + ["ridge_rel", "shrinkage"], sort=False).valid.transform("all")
        g["joint_factor"] = g.groupby(idx + ["ridge_rel", "shrinkage"], sort=False).factor_valid.transform("all")
        for (ridge, alpha, method), h in g.groupby(PARAMS, sort=False):
            n = len(h)
            counts = h.ratio_status.value_counts().to_dict()
            for gate, ratio_mask, factor_mask in (
                ("method_specific", h.valid, h.factor_valid),
                ("M2_M3_common", h.joint_ratio, h.joint_factor),
                ("fixed_all_grid", h.fixed_ratio, h.fixed_factor)):
                ratio = h[ratio_mask]
                factor = h[factor_mask]
                base = ratio[ratio.phase == "baseline"]
                high = ratio[ratio.phase.isin(["high", "ictal_full"])]
                fb = factor[factor.phase == "baseline"]
                fh = factor[factor.phase.isin(["high", "ictal_full"])]
                # The original EEG pooled normalization requires at least five
                # pre-onset endpoints. It does not impose five seizure endpoints.
                min_base, min_high = (8, 8) if dataset == "EHG" else (5, 1)
                ra_ok = len(base) >= min_base and len(high) >= min_high
                factor_ok = len(fb) >= min_base and len(fh) >= min_high
                row = dict(dataset=dataset, unit=unit, person=person,
                           ridge_rel=ridge, shrinkage=alpha, method=method,
                           margin=label, gate=gate, n_endpoints=n,
                           n_ratio_valid=int(h.valid.sum()),
                           n_factor_valid=int(h.factor_valid.sum()),
                           n_gate_ratio=int(ratio_mask.sum()),
                           n_gate_factor=int(factor_mask.sum()),
                           n_baseline_ratio=len(base), n_event_ratio=len(high),
                           n_baseline_factor=len(fb), n_event_factor=len(fh),
                           n_source_rejected=int((~h.source_valid).sum()),
                           n_full_margin_rejected=int((h.source_valid &
                                                ~(h.rho_full < 1.0-max(margin, 0))).sum()),
                           n_reduced_margin_rejected=int((h.source_valid &
                                                ~(h.rho_reduced < 1.0-max(margin, 0))).sum()),
                           n_near_degenerate=int((h.factor_status == "near_degenerate_eigenvalues").sum()),
                           n_fit_rejected=int((h.fit_status != "ok").sum()),
                           n_plane_rejected=counts.get("plane_rejected", 0),
                           n_negative_real=counts.get("negative_real_multiplier", 0),
                           n_reduced_unstable=counts.get("reduced_unstable", 0)+
                                               counts.get("reduced_unstable_or_margin", 0),
                           n_full_unstable=counts.get("full_operator_unstable", 0),
                           n_other_rejected=int(sum(v for k,v in counts.items() if k not in
                               {"ok","fit_rejected","nonfinite_or_short","rank_or_condition",
                                "ridge_solve_failure","plane_rejected","negative_real_multiplier",
                                "reduced_unstable","reduced_unstable_or_margin","full_operator_unstable"})))
                base_med=float(base.R_A.median()) if len(base) else np.nan
                high_med=float(high.R_A.median()) if len(high) else np.nan
                if dataset == "EEG":
                    # Match the pooled figure: each seizure is divided by its
                    # own positive median over -50 <= tau < 0 s.
                    ra_ok=ra_ok and np.isfinite(base_med) and base_med>0
                    row["RA_median_difference"]=(high_med/base_med-1.0) if ra_ok else np.nan
                    row["RA_baseline_median"]=1.0 if ra_ok else np.nan
                    row["RA_event_median"]=high_med/base_med if ra_ok else np.nan
                    row["RA_baseline_median_absolute"]=base_med
                    row["RA_event_median_absolute"]=high_med
                else:
                    row["RA_median_difference"]=(high_med-base_med) if ra_ok else np.nan
                    row["RA_baseline_median"]=base_med
                    row["RA_event_median"]=high_med
                if factor_ok:
                    for col in ("R_A", "K", "Kc"):
                        row[col+"_log2_contrast"] = float(np.log2(fh[col]).mean() -
                                                        np.log2(fb[col]).mean())
                        row[col+"_baseline_median"] = float(fb[col].median())
                        row[col+"_event_median"] = float(fh[col].median())
                    residual = row["R_A_log2_contrast"]-row["K_log2_contrast"]+row["Kc_log2_contrast"]
                    if abs(residual) > 2e-5:
                        raise RuntimeError(f"Log decomposition failed for {unit}: {residual}")
                    row["log_identity_residual"] = float(residual)
                output.append(row)
    return output


def bootstrap_people(values: np.ndarray, seed: int):
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    draws = np.median(values[rng.integers(0, len(values), size=(4000, len(values)))], axis=1)
    return (float(np.median(values)), float(np.quantile(values, .25)),
            float(np.quantile(values, .75)),
            float(np.quantile(draws, .025)), float(np.quantile(draws, .975)))


def cohort_summary(unit_df: pd.DataFrame):
    # EHG: median of recording effects within person, mirroring the manuscript.
    # EEG: median of seizure effects within independent patient, with chb21
    # mapped to chb01 in run_cohort_grid.py.
    keys = ["dataset", "ridge_rel", "shrinkage", "method", "margin", "gate"]
    metrics = ["RA_median_difference", "R_A_log2_contrast", "K_log2_contrast", "Kc_log2_contrast"]
    person = unit_df.groupby(keys+["person"], as_index=False)[metrics].median()
    rows=[]
    for key, g in person.groupby(keys, sort=False):
        row=dict(zip(keys,key))
        for j,col in enumerate(metrics):
            x=g[col].to_numpy(float)
            seed=(20261199 if key[0]=="EHG" else 20261228)+j
            med,q25,q75,lo,hi=bootstrap_people(x,seed)
            row[col+"_median"]=med;row[col+"_q25"]=q25;row[col+"_q75"]=q75
            row[col+"_ci95_low"]=lo;row[col+"_ci95_high"]=hi
            row[col+"_n_people"]=int(np.isfinite(x).sum())
        h=unit_df
        for k,v in row.items():
            if k in keys:h=h[h[k]==v]
        row["n_units_with_ratio_contrast"]=int(h.RA_median_difference.notna().sum())
        row["n_units_with_factor_contrast"]=int(h.R_A_log2_contrast.notna().sum())
        row["n_endpoints_total"]=int(h.n_endpoints.sum())
        row["n_gate_ratio_total"]=int(h.n_gate_ratio.sum())
        row["n_gate_factor_total"]=int(h.n_gate_factor.sum())
        row["n_units_with_any_gate_ratio"]=int((h.n_gate_ratio>0).sum())
        row["n_people_with_any_gate_ratio"]=int(h.loc[h.n_gate_ratio>0,"person"].nunique())
        rows.append(row)
    return person,pd.DataFrame(rows)


def exact_log_summary(unit_df: pd.DataFrame):
    # Linearity of means maintains exact log-factor closure. Equal weight per
    # recording/seizure within person, then equal weight per person.
    keys = ["dataset", "ridge_rel", "shrinkage", "method", "margin", "gate"]
    cols=["R_A_log2_contrast", "K_log2_contrast", "Kc_log2_contrast"]
    person=unit_df.groupby(keys+["person"],as_index=False)[cols].mean()
    rows=[]
    for key,g in person.groupby(keys,sort=False):
        a=g[cols].to_numpy(float)
        a=a[np.all(np.isfinite(a),axis=1)]
        row=dict(zip(keys,key),n_people=len(a))
        if len(a):
            mean=a.mean(axis=0)
            rng=np.random.default_rng(20261228)
            draws=a[rng.integers(0,len(a),size=(4000,len(a)))].mean(axis=1)
            for j,col in enumerate(cols):
                row[col]=float(mean[j])
                row[col+"_ci95_low"]=float(np.quantile(draws[:,j],.025))
                row[col+"_ci95_high"]=float(np.quantile(draws[:,j],.975))
            row["closure_residual"]=float(mean[0]-mean[1]+mean[2])
        rows.append(row)
    out=pd.DataFrame(rows)
    if np.nanmax(abs(out.closure_residual))>2e-5:
        raise RuntimeError("Cohort exact log closure failed")
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["EHG","EEG"], required=True)
    args=ap.parse_args()
    folder=HERE/("cohort_ehg_grid" if args.dataset=="EHG" else "cohort_eeg_grid")
    if args.dataset != "EEG":
        raise RuntimeError("The fully ictal secondary summary is EEG only")
    destination=folder/"secondary_fully_ictal_40s"
    destination.mkdir(exist_ok=True)
    expected=123 if args.dataset=="EHG" else 135
    files=sorted(folder.glob("*.csv.gz"))
    if len(files)!=expected:
        raise RuntimeError(f"Incomplete {args.dataset} cohort: {len(files)}/{expected} checkpoint files")
    rows=[]
    for i,path in enumerate(files,1):
        a=pd.read_csv(path)
        if args.dataset=="EHG":
            rows.extend(summarize_unit(a,args.dataset))
        else:
            for _,g in a.groupby("event_id",sort=False):
                rows.extend(summarize_unit(g,args.dataset))
        if i%10==0:print(f"summarized {i}/{len(files)}",flush=True)
    units=pd.DataFrame(rows)
    units.to_csv(destination/"unit_contrasts.csv",index=False)
    reasons=["n_endpoints","n_source_rejected","n_full_margin_rejected",
             "n_reduced_margin_rejected","n_near_degenerate","n_fit_rejected",
             "n_plane_rejected","n_negative_real","n_reduced_unstable",
             "n_full_unstable","n_other_rejected"]
    (units[units.gate=="method_specific"]
     .groupby(["dataset","ridge_rel","shrinkage","method","margin"],as_index=False)[reasons]
     .sum().to_csv(destination/"rejection_summary.csv",index=False))
    people,cohort=cohort_summary(units)
    people.to_csv(destination/"person_contrasts.csv",index=False)
    cohort.to_csv(destination/"cohort_summary.csv",index=False)
    exact_log_summary(units).to_csv(destination/"cohort_exact_log_decomposition.csv",index=False)
    print("wrote summaries",len(units),len(people),len(cohort),flush=True)


if __name__=="__main__":main()
