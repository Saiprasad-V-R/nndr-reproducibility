#!/usr/bin/env python3
"""Record window, event/recording, and person retention for each grid gate."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ["dataset", "ridge_rel", "shrinkage", "method", "margin", "gate"]

for dataset in ("EHG", "EEG"):
    folder = HERE / ("cohort_ehg_grid" if dataset == "EHG" else "cohort_eeg_grid")
    a = pd.read_csv(folder / "unit_contrasts.csv")
    if dataset == "EHG":
        a["record"] = a.unit
    else:
        pairs = []
        for f in sorted(folder.glob("*.csv.gz")):
            h = pd.read_csv(f, usecols=["event_id", "record"])
            pairs.append(h.drop_duplicates())
        mapping = pd.concat(pairs, ignore_index=True).rename(columns={"event_id": "unit"})
        if mapping.unit.duplicated().any():
            raise RuntimeError("Duplicate EEG event IDs in checkpoint mapping")
        a = a.merge(mapping, on="unit", validate="many_to_one")

    rows = []
    for key, h in a.groupby(KEYS, sort=False):
        active = h[h.n_gate_ratio > 0]
        contrast = h[h.RA_median_difference.notna()]
        factor = h[h.R_A_log2_contrast.notna()]
        rows.append(dict(zip(KEYS, key),
                         windows_total=int(h.n_endpoints.sum()),
                         windows_ratio_retained=int(h.n_gate_ratio.sum()),
                         windows_factor_retained=int(h.n_gate_factor.sum()),
                         units_total=h.unit.nunique(),
                         units_with_ratio_windows=active.unit.nunique(),
                         units_with_contrast=contrast.unit.nunique(),
                         units_with_factor_contrast=factor.unit.nunique(),
                         recordings_total=h.record.nunique(),
                         recordings_with_ratio_windows=active.record.nunique(),
                         recordings_with_contrast=contrast.record.nunique(),
                         people_total=h.person.nunique(),
                         people_with_ratio_windows=active.person.nunique(),
                         people_with_contrast=contrast.person.nunique()))
    out = pd.DataFrame(rows)
    out.to_csv(folder / "retention_summary.csv", index=False)
    print(dataset, len(out), "grid rows")
