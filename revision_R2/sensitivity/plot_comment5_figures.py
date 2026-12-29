#!/usr/bin/env python3
"""Create Comment 5 figures from saved numerical rows; never synthesize data."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/"figures"
OUT.mkdir(exist_ok=True)
COLORS={"M2":"#d46b24","M3":"#2569a7"}


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
                         "axes.labelsize":9, "xtick.labelsize":8, "ytick.labelsize":8,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "pdf.fonttype":42, "svg.fonttype":"none", "savefig.facecolor":"white"})


def save(fig,name):
    for ext in ("pdf","png","svg"):
        fig.savefig(OUT/(name+"."+ext),dpi=320,bbox_inches="tight")
    plt.close(fig)


def representative(dataset):
    style()
    source=HERE/("representative_ehg_baseline/EHG_window_sensitivity.csv" if dataset=="EHG"
                  else "representative_eeg_baseline/EEG_window_sensitivity.csv")
    d=pd.read_csv(source)
    if dataset=="EHG":
        fig,ax=plt.subplots(4,1,figsize=(7.09,8.0),sharex=True,
                            gridspec_kw={"height_ratios":[.8,1,1,1]})
        one=d[d.method=="M2"]
        ax[0].plot(one.time_end_s/60,one.activity,color="0.25",lw=.95)
        ax[0].set_ylabel("EHG activity\n(µV)")
        x=d.time_end_s/60
        xlabel="Window end (min)"
        name="Fig1_EHG_representative_decomposition"
    else:
        fig,ax=plt.subplots(4,1,figsize=(7.09,7.4),sharex=True,
                            gridspec_kw={"height_ratios":[.32,1,1,1]})
        ax[0].axvspan(0,40,color="0.85",lw=0)
        ax[0].text(20,.5,"Annotated seizure",ha="center",va="center",fontsize=8)
        ax[0].set_ylim(0,1);ax[0].set_yticks([])
        x=d.time_end_s
        xlabel="Window end relative to onset (s)"
        name="Fig2_EEG_representative_decomposition"
    for j,(col,ylabel) in enumerate((("R_A",r"$R_A$"),("K",r"$K$"),("Kc",r"$K_c$")),1):
        for method in ("M2","M3"):
            g=d[d.method==method]
            xx=g.time_end_s/60 if dataset=="EHG" else g.time_end_s
            yy=g[col].where(np.isfinite(g[col]))
            ax[j].plot(xx,yy,color=COLORS[method],lw=.9,label=method)
        ax[j].set_ylabel(ylabel)
        ax[j].grid(axis="y",alpha=.18,lw=.5)
        if dataset=="EEG":
            ax[j].axvspan(0,40,color="0.92",lw=0,zorder=-2)
            ax[j].axvline(0,color="0.45",lw=.6)
        if col=="R_A":ax[j].axhline(1,color="0.45",lw=.7,ls="--")
    ax[1].legend(frameon=False,ncol=2,loc="upper right")
    ax[-1].set_xlabel(xlabel)
    fig.align_ylabels(ax)
    fig.subplots_adjust(hspace=.15,left=.13,right=.97,bottom=.09,top=.97)
    save(fig,name)


def cohort_decomposition():
    style()
    fig,axes=plt.subplots(1,2,figsize=(8.0,3.7),sharey=False)
    x=np.arange(3);width=.34
    for ax,dataset in zip(axes,("EHG","EEG")):
        p=HERE/("cohort_ehg_grid" if dataset=="EHG" else "cohort_eeg_grid")/"cohort_exact_log_decomposition.csv"
        a=pd.read_csv(p)
        a=a[(a.ridge_rel==.003)&(a.shrinkage==(.10 if dataset=="EHG" else .05))&
            (a.margin=="source")&(a.gate=="M2_M3_common")]
        for i,method in enumerate(("M2","M3")):
            r=a[a.method==method].iloc[0]
            cols=["R_A_log2_contrast","K_log2_contrast","Kc_log2_contrast"]
            values=np.array([r[cols[0]],r[cols[1]],-r[cols[2]]],float)
            lower=np.array([r[cols[0]+"_ci95_low"],r[cols[1]+"_ci95_low"],-r[cols[2]+"_ci95_high"]],float)
            upper=np.array([r[cols[0]+"_ci95_high"],r[cols[1]+"_ci95_high"],-r[cols[2]+"_ci95_low"]],float)
            pos=x+(i-.5)*width
            ax.bar(pos,values,width,color=COLORS[method],alpha=.78,label=f"{method} (n={int(r.n_people)})")
            ax.errorbar(pos,values,yerr=[values-lower,upper-values],fmt="none",ecolor="0.15",lw=.8,capsize=2)
        ax.axhline(0,color="0.35",lw=.7)
        ax.set_xticks(x,[r"$\Delta\log_2 R_A$",r"$\Delta\log_2 K$",r"$-\Delta\log_2 K_c$"])
        ax.set_title(dataset,fontsize=10)
        ax.grid(axis="y",alpha=.18,lw=.5)
        ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel("Mean log contrast across people")
    fig.subplots_adjust(left=.10,right=.98,bottom=.21,top=.90,wspace=.30)
    save(fig,"Fig3_cohort_decomposition")


def sensitivity_heatmaps():
    style()
    fig,axes=plt.subplots(4,2,figsize=(7.8,9.5),gridspec_kw={"wspace":.40,"hspace":.52})
    for i,(dataset,method) in enumerate((("EHG","M2"),("EHG","M3"),("EEG","M2"),("EEG","M3"))):
        a=pd.read_csv(HERE/("cohort_ehg_grid" if dataset=="EHG" else "cohort_eeg_grid")/"cohort_summary.csv")
        alpha=[0,.1,.2] if dataset=="EHG" else [0,.05,.1]
        ridges=[.001,.003,.01]
        metric="RA_median_difference_median"
        q=a[(a.method==method)&(a.margin=="source")&(a.gate=="method_specific")]
        v=np.array([[q[np.isclose(q.ridge_rel,r)&np.isclose(q.shrinkage,s)][metric].iloc[0]
                     for s in alpha] for r in ridges])
        z=a[(a.method==method)&(a.margin=="joint_0.005")&(a.gate=="method_specific")]
        def rate_at(r,s):
            row=z[np.isclose(z.ridge_rel,r)&np.isclose(z.shrinkage,s)].iloc[0]
            return row.n_gate_ratio_total/row.n_endpoints_total
        rate=np.array([[rate_at(r,s) for s in alpha] for r in ridges],dtype=float)
        for j,(matrix,cmap,label) in enumerate(((v,"RdBu_r","Median $R_A$ contrast" if dataset=="EHG" else "Median baseline-relative $R_A$ contrast"),
                                                (rate,"viridis","Joint-stability admissibility"))):
            ax=axes[i,j]
            if j==0:
                finite=matrix[np.isfinite(matrix)]
                lim=max(abs(finite.min()),abs(finite.max())) if len(finite) else 1
                image=ax.imshow(matrix,cmap=cmap,vmin=-lim,vmax=lim,aspect="auto")
            else:image=ax.imshow(matrix,cmap=cmap,vmin=0,vmax=1,aspect="auto")
            ax.set_xticks(range(3),[f"{s:g}" for s in alpha]);ax.set_yticks(range(3),[f"{r:g}" for r in ridges])
            ax.set_xlabel("Shrinkage weight");ax.set_ylabel("Relative ridge")
            ax.set_title(f"{dataset} {method}: {label}",fontsize=9)
            for row in range(3):
                for col in range(3):
                    value=matrix[row,col]
                    color="white" if (j==1 and value<.45) or (j==0 and abs(value)>.55*lim) else "black"
                    ax.text(col,row,"—" if not np.isfinite(value) else
                            (f"{value:.3f}" if j==1 else f"{value:.2f}"),
                            ha="center",va="center",fontsize=8,color=color)
            fig.colorbar(image,ax=ax,fraction=.045,pad=.025)
    fig.subplots_adjust(left=.08,right=.95,bottom=.06,top=.97)
    save(fig,"Fig4_sensitivity_heatmaps")


def main():
    representative("EHG")
    representative("EEG")
    if (HERE/"cohort_ehg_grid/cohort_summary.csv").exists() and (HERE/"cohort_eeg_grid/cohort_summary.csv").exists():
        cohort_decomposition()
        sensitivity_heatmaps()


if __name__=="__main__":main()
