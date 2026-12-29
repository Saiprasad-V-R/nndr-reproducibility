#!/usr/bin/env python3
"""Post-process saved trials and cohort windows: no fit or simulation."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'
P=argparse.ArgumentParser()
P.add_argument('--checkpoint-root',type=Path,help='Original Comment5 folder; if omitted uses packaged reference checkpoint subset')
args=P.parse_args()
def stats(d,keys):
    rows=[]
    for key,g in d.groupby(keys,sort=True):
        valid=g[g.valid.eq(1)]
        joint=g[g.joint_valid.eq(1)]
        row=dict(zip(keys,key))
        row.update(n_fits=len(g),n_valid=len(valid),admissible_fraction=len(valid)/len(g),n_joint_valid=len(joint),joint_admissible_fraction=len(joint)/len(g))
        for label,series in [('angle',g.angle_deg),('log_error',valid.absolute_log_ratio),('joint_log_error',joint.absolute_log_ratio),('R_hat',valid.R_hat),('operator_error_F',g.get('operator_error_F',pd.Series(dtype=float)))]:
            z=series.replace([np.inf,-np.inf],np.nan).dropna()
            row[label+'_n']=len(z)
            for q,n in [(.1,'q10'),(.5,'median'),(.9,'q90')]:row[label+'_'+n]=z.quantile(q) if len(z) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
f=pd.read_csv(D/'fig6_trials.csv')
s=stats(f,['axis','x','N','M','T_train','target_R','method'])
assert len(s)==184 and s.n_fits.eq(20).all()
assert not f.duplicated(['axis','x','target_R','method','rep']).any()
s.to_csv(D/'fig6_percentiles.csv',index=False)
s0=pd.read_csv(D/'table_s2_original_trials.csv')
s0['valid']=(s0.R_status.eq('ok')&np.isfinite(s0.R_hat)&s0.R_hat.gt(0)).astype(int)
s0['joint_valid']=(s0.valid.eq(1)&s0.rhoFhat.lt(1)).astype(int)
s0['absolute_log_ratio']=s0.abs_log10_error
s1=pd.read_csv(D/'table_s2_trials.csv')
for name,df in [('original',s0),('near_threshold',s1)]:
    assert not df.duplicated(['beta','R_target','seed_index','method']).any()
    z=stats(df,['R_target','method']); assert z.n_fits.eq(40).all()
    z.to_csv(D/f'table_s2_{name}_percentiles.csv',index=False)
    stats(df,['beta','R_target','method']).to_csv(D/f'table_s2_{name}_by_beta.csv',index=False)
# Reference settings: reconstruct Delta from the saved spectral gap and
# reduced spectral radius, independently of the saved Kc.
def collect(ds,alpha):
    dest=D/f'{ds}_reference_checkpoints.csv.gz'
    if args.checkpoint_root:
        folder=args.checkpoint_root/f'cohort_{ds.lower()}_grid'
        files=sorted(folder.glob('*.csv.gz'))
        assert len(files)==(123 if ds=='EHG' else 135)
        parts=[]
        for p in files:
            x=pd.read_csv(p)
            x=x[np.isclose(x.ridge_rel,.003)&np.isclose(x.shrinkage,alpha)]
            parts.append(x)
        x=pd.concat(parts,ignore_index=True)
        x.to_csv(dest,index=False,compression='gzip')
    else: x=pd.read_csv(dest)
    assert len(x)==(157552 if ds=='EHG' else 45756),(ds,len(x))
    return x
metrics=['delta','gamma_slow','complex_pct','log2Kc','log2K','log2RA']
units=[]; branch_units=[]; validation=[]
for ds,alpha,dt in [('EHG',.10,.1),('EEG',.05,1/32)]:
    x=collect(ds,alpha)
    idx=['record','window_index'] if ds=='EHG' else ['event_id','tau_end_s']
    assert x.groupby(idx).size().eq(2).all()
    x['eligible']=np.isfinite(x.R_A)&x.R_A.gt(0)&x.factor_status.eq('ok')&x.K.gt(0)&x.Kc.gt(0)
    x['gamma_slow']=-np.log(x.rho_reduced)/dt
    c=x.spectral_type.eq('complex_pair')
    x['complex_pct']=c.astype(float)*100
    gap=x.rate_splitting
    x['delta']=np.where(c,gap/(2*x.gamma_slow),gap/(2*x.gamma_slow+gap))
    for m,col in [('log2Kc','Kc'),('log2K','K'),('log2RA','R_A')]:x[m]=np.log2(x[col])
    test=x[x.eligible].copy()
    d=test.delta.to_numpy(); k=test.Kc.to_numpy(); is_c=test.spectral_type.eq('complex_pair').to_numpy()
    root=np.sqrt(np.maximum(0,1-d[~is_c]**2))
    kre=np.sqrt(root*(1+root))/d[~is_c]
    kcx=np.sqrt(np.hypot(1,d[is_c])+1)/d[is_c]
    rel=np.concatenate([abs(kre/k[~is_c]-1),abs(kcx/k[is_c]-1)])
    assert np.isfinite(rel).all() and rel.max()<1e-4,(ds,rel.max())
    validation.append({'dataset':ds,'n_positive_factor_rows':len(test),'max_relative_Kc_residual':float(rel.max()),'median_relative_Kc_residual':float(np.median(rel))})
    for screen in ['source','joint_0.005']:
        ok=x.eligible.copy()
        if screen!='source':ok &= x.rho_full.lt(.995)&x.rho_reduced.lt(.995)
        h=x[ok.groupby([x[k] for k in idx]).transform('all')].copy()
        assert h[metrics].notna().all().all()
        unit_col='record' if ds=='EHG' else 'event_id'
        high='high' if ds=='EHG' else 'ictal_endpoint'
        for (unit,person,method),g in h.groupby([unit_col,'person','method']):
            b=g[g.phase.eq('baseline')]; e=g[g.phase.eq(high)]
            min_b,min_e=(8,8) if ds=='EHG' else (5,1)
            if len(b)<min_b or len(e)<min_e: continue
            base=dict(dataset=ds,screen=screen,unit=unit,person=person,method=method,n_baseline=len(b),n_event=len(e))
            for case,z in [('baseline',b),('event',e)]:
                base.update({m+'_'+case:z[m].mean() for m in metrics})
            for m in metrics:base[m+'_contrast']=base[m+'_event']-base[m+'_baseline']
            units.append(base)
            for branch in ['real_pair','complex_pair']:
                bb=b[b.spectral_type.eq(branch)];ee=e[e.spectral_type.eq(branch)]
                # Branch-specific classes require same minimum class counts.
                if len(bb)<min_b or len(ee)<min_e:continue
                k={k:base[k] for k in ['dataset','screen','unit','person','method']}
                k.update(branch=branch,n_baseline=len(bb),n_event=len(ee))
                for m in ['delta','gamma_slow','log2Kc']:
                    k[m+'_baseline']=bb[m].mean();k[m+'_event']=ee[m].mean();k[m+'_contrast']=k[m+'_event']-k[m+'_baseline']
                branch_units.append(k)
u=pd.DataFrame(units);u.to_csv(D/'spectral_unit_summary.csv',index=False)
br=pd.DataFrame(branch_units);br.to_csv(D/'spectral_branch_unit_summary.csv',index=False)
def cohort(u,keys,metrics,name):
    cols=[m+'_'+p for m in metrics for p in ['baseline','event','contrast']]
    pp=u.groupby(keys+['person'],as_index=False)[cols].mean()
    rows=[]
    for k,g in pp.groupby(keys):
        n=len(g); vals=g[cols].to_numpy()
        assert np.isfinite(vals).all()
        samples=vals[np.random.default_rng(20261228).integers(0,n,(4000,n))].mean(axis=1)
        row=dict(zip(keys,k)); row['n_people']=n
        for j,col in enumerate(cols):
            row[col]=vals[:,j].mean()
            row[col+'_lo']=np.quantile(samples[:,j],.025)
            row[col+'_hi']=np.quantile(samples[:,j],.975)
        mask=np.ones(len(u),dtype=bool)
        for col,v in zip(keys,k):mask &= u[col].eq(v)
        q=u[mask];row['n_units']=len(q);row['n_baseline_windows']=q.n_baseline.sum();row['n_event_windows']=q.n_event.sum()
        rows.append(row)
    pp.to_csv(D/f'{name}_person.csv',index=False)
    pd.DataFrame(rows).to_csv(D/f'{name}_cohort.csv',index=False)
    return pd.DataFrame(rows)
a=cohort(u,['dataset','screen','method'],metrics,'spectral')
cohort(br,['dataset','screen','method','branch'],['delta','gamma_slow','log2Kc'],'spectral_branch')
# Recalculate old factor contrasts on identical windows to cross-check.
for ds in ['EHG','EEG']:
    old=pd.read_csv(D/f'{ds}_exact_log.csv');alpha=.1 if ds=='EHG' else .05
    for _,r in a[a.dataset.eq(ds)].iterrows():
        q=old[np.isclose(old.ridge_rel,.003)&np.isclose(old.shrinkage,alpha)&old.method.eq(r.method)&old.margin.eq(r.screen)&old.gate.eq('M2_M3_common')].iloc[0]
        assert q.n_people==r.n_people
        for m,orig in [('log2Kc','Kc_log2_contrast'),('log2K','K_log2_contrast'),('log2RA','R_A_log2_contrast')]:
            assert abs(q[orig]-r[m+'_contrast'])<1e-10
(D/'spectral_validation.json').write_text(json.dumps(validation,indent=2))
print(a[['dataset','screen','method','n_people','n_units','delta_baseline','delta_event','gamma_slow_baseline','gamma_slow_event','complex_pct_baseline','complex_pct_event','log2Kc_contrast']].to_string(index=False))
print(validation)
