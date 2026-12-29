#!/usr/bin/env python3
"""R2 comment 4 exploratory reproducibility study, preserving archived estimators."""
import argparse, importlib.util, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source'/'synthetic'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def module(n, f):
    spec=importlib.util.spec_from_file_location(n,f)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod
f6=module('fig6_original',SRC/'Figure_06/calculation/01_baseline_reproduction/fig06/run.py')
f8=module('fig8_original',SRC/'Figure_08/calculation/01_baseline_reproduction/fig08/run.py')
KAPPAS=pd.read_csv(f6.OUT/'T01_fig06_target_kappas.csv')
def ref6(n,target):
    saved=KAPPAS[(KAPPAS.N==n)&(KAPPAS.target_R==target)].iloc[0]
    F=f6.operator_at_kappa(f6.operator_bank(n),float(saved.kappa))
    m=f6.m2_multistart(F,seed=0,restarts=f6.CFG['reference_restarts'],iterations=f6.CFG['reference_iterations'])
    Q=m['Q']; d=f6.reduced_diagnostics(Q.T@F@Q)
    if d['status']!='ok' or abs(d['R_variance']-saved.achieved_R)>1e-7:
        raise RuntimeError(f'population reference differs: {n=} {target=} {d["R_variance"]=} {saved.achieved_R=}')
    return dict(F=F,Q=Q,kappa=saved.kappa,R=d['R_variance'],R_sigma=d['R_sigma'])
def condition6(axis,x,n,m,t,target,ref,seed,rep):
    noise=f6.CFG['sigma_noise']*np.random.default_rng(seed).standard_normal((m,t,n))
    rows=f6.one_condition(axis,x,n,m,t,target,ref,noise)
    for r in rows:
        r.update(rep=rep,data_seed=seed,full_stable=int(r['rho_Fhat']<1),
            joint_valid=int(r['valid'] and r['rho_Fhat']<1))
    return rows
def condition8(beta,target,seed_index,seed):
    cfg=f8.CONFIG
    Fz,F,O,Qstar,star=f8.operator(beta,target,seed_index,cfg)
    X,Y=f8.simulate_z(Fz,cfg['M'],cfg['T_train'],cfg['innovation_sd'],seed)
    Fhat=O@f8.ridge_fit(X,Y,cfg['ridge_abs'])@O.T
    rho=f8.spectral_radius(Fhat)
    rows=[]
    for method in ['M2','M3']:
        Q=(f8.m2_multistart(Fhat,seed=seed_index,restarts=cfg['m2_restarts'],iterations=cfg['m2_iterations'])['Q'] if method=='M2' else f8.m3_plane(Fhat)[0])
        d=f8.reduced_diagnostics(Q.T@Fhat@Q)
        R=d['R_variance']; valid=int(d['status']=='ok' and np.isfinite(R) and R>0)
        rows.append(dict(beta=beta,R_target=target,R_star=star['R_variance'],seed_index=seed_index,data_seed=seed,method=method,
            angle_deg=f8.principal_angle_deg(Q,Qstar),R_hat=R if valid else np.nan,
            absolute_log_ratio=abs(np.log10(R/star['R_variance'])) if valid else np.nan,
            valid=valid,status=d['status'],rho_Fhat=rho,full_stable=int(rho<1),joint_valid=int(valid and rho<1)))
    return rows
def stats(df,keys):
    rows=[]
    for key,g in df.groupby(keys,sort=True):
        if not isinstance(key,tuple):key=(key,)
        valid=g[g.valid==1]
        joint=g[g.joint_valid==1]
        angle=g.angle_deg.dropna()
        r=dict(zip(keys,key))
        r.update(n_fits=len(g),valid_n=len(valid),admissible_fraction=len(valid)/len(g),
            joint_valid_n=len(joint),joint_admissible_fraction=len(joint)/len(g),
            joint_log_error_median=joint.absolute_log_ratio.median(),joint_log_error_q25=joint.absolute_log_ratio.quantile(.25),joint_log_error_q75=joint.absolute_log_ratio.quantile(.75),
            joint_factor2_all_fraction=float((joint.absolute_log_ratio<=np.log10(2)).sum()/len(g)),
            angle_n=len(angle),angle_q25=angle.quantile(.25),angle_median=angle.median(),angle_q75=angle.quantile(.75),angle_q90=angle.quantile(.90),
            log_error_n=len(valid),log_error_q25=valid.absolute_log_ratio.quantile(.25),log_error_median=valid.absolute_log_ratio.median(),
            log_error_q75=valid.absolute_log_ratio.quantile(.75),log_error_q90=valid.absolute_log_ratio.quantile(.90),
            factor2_all_n=int((valid.absolute_log_ratio<=np.log10(2)).sum()),factor2_all_fraction=float((valid.absolute_log_ratio<=np.log10(2)).sum()/len(g)),
            status_counts=json.dumps(g.status.value_counts().to_dict(),sort_keys=True))
        rows.append(r)
    return pd.DataFrame(rows)
def main():
    global OUT
    ap=argparse.ArgumentParser()
    ap.add_argument('--replicates',type=int,default=10)
    ap.add_argument('--output',type=Path,default=OUT)
    ap.add_argument('--full-fig6',action='store_true')
    ap.add_argument('--full-table',action='store_true',help='include every original beta, seed and additional target')
    args=ap.parse_args()
    OUT=args.output.resolve(); OUT.mkdir(parents=True,exist_ok=True)
    t0=time.time()
    with threadpool_limits(limits=1):
        # Reproduce one archived condition before any novel study.
        ar=pd.read_csv(SRC/'Figure_06/data/T01_fig06_full_results.csv')
        ref=ref6(100,1.0)
        base=f6.CFG['training_seed']+100003*100
        old=condition6('M',25,100,25,200,1.,ref,base,-1)
        validation=[]
        for r in old:
            a=ar[(ar.axis=='M')&(ar.x==25)&(ar.target_R==1)&(ar.method==r['method'])].iloc[0]
            validation.append(dict(experiment='Fig6',method=r['method'],angle_archived=a.angle_deg,angle_rerun=r['angle_deg'],
                R_archived=a.R_hat,R_rerun=r['R_hat'],status_match=bool(a.status==r['status'])))
        ar8=pd.read_csv(SRC/'Figure_08/data/T01_fig08_full_results.csv')
        old8=condition8(.25,1.,0,200026)
        for r in old8:
            a=ar8[(ar8.beta==.25)&(ar8.R_target==1.)&(ar8.seed_index==0)&(ar8.method==r['method'])].iloc[0]
            validation.append(dict(experiment='TableS2',method=r['method'],angle_archived=a.angle_deg,angle_rerun=r['angle_deg'],
                R_archived=a.R_hat,R_rerun=r['R_hat'],status_match=bool(a.R_status==r['status'])))
        v=pd.DataFrame(validation);v.to_csv(OUT/'baseline_reproduction.csv',index=False)
        assert v.status_match.all() and np.max(abs(v.angle_archived-v.angle_rerun))<1e-4 and np.max(abs(v.R_archived-v.R_rerun))<1e-5, v
        print(v.to_string(index=False),flush=True)
        # Figure 6: initial M scan subset; full option follows exact original grids.
        cfg=f6.CFG
        conditions=[]
        axes=('M','N','T','N_M1','T_M1') if args.full_fig6 else ('M',)
        for axis in axes:
            vals=(cfg['M_values'] if axis=='M' else cfg['N_values'] if axis.startswith('N') else cfg['T_values']) if args.full_fig6 else [1,25,100]
            for x in vals:
                n=100 if not axis.startswith('N') else x
                m=x if axis=='M' else 1 if axis.endswith('_M1') else 25
                t=x if axis.startswith('T') else 200
                for target in [1.] if axis.endswith('_M1') else cfg['reference_R_targets']:
                    conditions.append((axis,x,n,m,t,target))
        refs={}
        rows=[]
        for axis,x,n,m,t,target in conditions:
            key=(n,target)
            if key not in refs:refs[key]=ref6(n,target)
            for rep in range(args.replicates):
                # Shared innovations across targets for paired comparisons, independent replicates.
                seed=int(np.random.SeedSequence([6112026, n,m,t,rep]).generate_state(1)[0])
                rows.extend(condition6(axis,x,n,m,t,target,refs[key],seed,rep))
            pd.DataFrame(rows).to_csv(OUT/'fig6_trials.csv',index=False)
            print(f'Fig6 {axis}={x} target={target} finished ({time.time()-t0:.1f}s)',flush=True)
        f=pd.DataFrame(rows)
        stats(f,['axis','x','N','M','T_train','target_R','method']).to_csv(OUT/'fig6_summary.csv',index=False)
        # Table S2 baseline archived 40 fits; additionally use fresh noise across threshold.
        rows=[]
        betas=f8.CONFIG['beta_values'] if args.full_table else [.25,2.25]
        targets=[.8,.95,1.,1.05,1.2]
        for beta in betas:
            for seed_index in f8.CONFIG['seed_indices']:
                seed=int(np.random.SeedSequence([8122026,int(100*beta),seed_index]).generate_state(1)[0])
                for target in targets:
                    rows.extend(condition8(beta,target,seed_index,seed))
            pd.DataFrame(rows).to_csv(OUT/'table_s2_trials.csv',index=False)
            print(f'Table S2 beta={beta} finished ({time.time()-t0:.1f}s)',flush=True)
        b=pd.DataFrame(rows)
        stats(b,['R_target','method']).to_csv(OUT/'table_s2_summary.csv',index=False)
        stats(b,['beta','R_target','method']).to_csv(OUT/'table_s2_by_beta.csv',index=False)
        (OUT/'run_manifest.json').write_text(json.dumps(dict(fig6_replicates=args.replicates,full_fig6=args.full_fig6,full_table=args.full_table,
            fig6_n_conditions=len(conditions),fig6_n_fits=len(f)//2,table_n_fits=len(b)//2,elapsed_seconds=time.time()-t0,
            numpy=np.__version__,pandas=pd.__version__,source_tree='5539ae1fe07b2038e8b2fd2e06ccad54f2d2ca0d'),indent=2))
if __name__=='__main__':main()
