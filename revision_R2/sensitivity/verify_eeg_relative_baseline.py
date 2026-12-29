#!/usr/bin/env python3
"""Check nominal pooled EEG baseline normalization against final figure rows."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("NNDR_EEG_FINAL", str(Path(os.environ.get("NNDR_EEG_ROOT", "data/eeg")) / "NNDR_Pooled_Seizure_Manuscript_Style_v2" / "data"))).expanduser().resolve() / "individual_seizure_diagnostics.csv"
frames = []
for path in sorted((HERE/'cohort_eeg_grid').glob('*.csv.gz')):
    a = pd.read_csv(path, usecols=['event_id','tau_end_s','ridge_rel','shrinkage','method','R_A'])
    a = a[np.isclose(a.ridge_rel,.003) & np.isclose(a.shrinkage,.05)]
    frames.append(a[['event_id','tau_end_s','method','R_A']])
a = pd.concat(frames, ignore_index=True)
baseline = (a[(a.tau_end_s >= -50) & (a.tau_end_s < 0)]
            .groupby(['event_id','method']).R_A.agg(['median','count']))
a = a.join(baseline, on=['event_id','method'])
a['relative'] = (a.R_A/a['median']).where((a['count'] >= 5) & (a['median'] > 0))

b = pd.read_csv(SOURCE, low_memory=False)
b = b[(b.diagnostic == 'R_A') & (b.primary_included == True)]
m = a.merge(b, left_on=['event_id','tau_end_s','method'],
            right_on=['event_id','window_end_relative_s','method'], validate='one_to_one')
if len(a) != 45756 or len(b) != 45756 or len(m) != 45756:
    raise RuntimeError('Pooled EEG figure row inventory mismatch')
result = {'source': str(SOURCE), 'rows': len(m), 'baseline_minimum_valid_windows': 5}
for method, g in m.groupby('method'):
    if not np.array_equal(g.relative.notna(), g.baseline_relative_value.notna()):
        raise RuntimeError(f'{method} baseline-relative admissibility mismatch')
    good = g.relative.notna()
    delta = np.abs(g.loc[good,'relative'] - g.loc[good,'baseline_relative_value'])
    relative = delta/np.maximum(abs(g.loc[good,'baseline_relative_value']),1e-12)
    if not np.allclose(g.loc[good,'relative'],g.loc[good,'baseline_relative_value'],
                       rtol=2e-6,atol=1e-8):
        raise RuntimeError(f'{method} baseline-relative numerical mismatch')
    result[method] = {'absolute_valid': int(g.R_A.notna().sum()),
                      'baseline_relative_valid': int(g.relative.notna().sum()),
                      'max_relative_difference': float(relative.max()),
                      'events_below_five_baseline_windows': int(
                          g.loc[g['count']<5,'event_id'].nunique())}
(HERE/'EEG_RELATIVE_BASELINE_VALIDATION.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
