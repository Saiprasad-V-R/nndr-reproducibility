#!/usr/bin/env python3
"""Final integrity and baseline-count checks on saved Comment 5 grids."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
EXPECTED={"EHG":{"files":123,"units":123,"endpoints":78776,"valid":{"M2":56746,"M3":59697}},
          "EEG":{"files":135,"units":182,"endpoints":22878,"valid":{"M2":20711,"M3":22687}}}


def inspect(dataset):
    spec=EXPECTED[dataset]
    folder=HERE/("cohort_ehg_grid" if dataset=="EHG" else "cohort_eeg_grid")
    files=sorted(folder.glob("*.csv.gz"))
    if len(files)!=spec["files"]:raise RuntimeError(f"{dataset}: {len(files)} files, expected {spec['files']}")
    units=set();people=set();nrows=0;max_abs=0.;max_rel=0.;valid={"M2":0,"M3":0};factor_ok=0
    endpoint_count=0
    for path in files:
        a=pd.read_csv(path)
        nrows+=len(a)
        units.update(a.record.unique() if dataset=="EHG" else a.event_id.unique())
        people.update(a.person.unique())
        key="window_index" if dataset=="EHG" else "tau_end_s"
        endpoint_count+=len(a[["record",key]].drop_duplicates()) if dataset=="EHG" else len(a[["event_id",key]].drop_duplicates())
        base=a[np.isclose(a.ridge_rel,.003)&np.isclose(a.shrinkage,.10 if dataset=="EHG" else .05)]
        for m in valid:
            valid[m]+=int(base[(base.method==m)&np.isfinite(base.R_A)].shape[0])
        good=a.factor_status=="ok"
        factor_ok+=int(good.sum())
        if good.any():
            err=np.abs(a.loc[good,"R_A"]-a.loc[good,"K"]/a.loc[good,"Kc"])
            max_abs=max(max_abs,float(err.max()))
            max_rel=max(max_rel,float((err/np.maximum(abs(a.loc[good,"R_A"]),1e-12)).max()))
        if len(a)!=18*len(a[["record",key]].drop_duplicates()) and dataset=="EHG":
            raise RuntimeError(f"{path.name}: incomplete EHG grid")
        if dataset=="EEG" and len(a)!=18*len(a[["event_id",key]].drop_duplicates()):
            raise RuntimeError(f"{path.name}: incomplete EEG grid")
    if len(units)!=spec["units"] or endpoint_count!=spec["endpoints"] or nrows!=18*spec["endpoints"]:
        raise RuntimeError(f"{dataset}: cohort size mismatch: {len(units)} units, {endpoint_count} endpoints, {nrows} rows")
    if valid!=spec["valid"]:raise RuntimeError(f"{dataset}: baseline validity mismatch: {valid} vs {spec['valid']}")
    if max_rel>1e-6:raise RuntimeError(f"{dataset}: factor identity relative error {max_rel}")
    return dict(dataset=dataset,files=len(files),units=len(units),people=len(people),
                endpoints=endpoint_count,rows=nrows,baseline_valid=valid,
                factor_ok_rows=factor_ok,max_identity_abs_error=max_abs,
                max_identity_relative_error=max_rel)


def main():
    report={d:inspect(d) for d in ("EHG","EEG")}
    (HERE/"COMPLETE_GRID_VALIDATION.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
