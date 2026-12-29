"""Manuscript figures from saved outputs only."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,ScalarFormatter
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data';O=ROOT/'figures'
mpl.rcParams.update({'font.family':'serif','font.serif':['Computer Modern Roman','Times New Roman','DejaVu Serif'],'mathtext.fontset':'cm','font.size':9.2,'axes.labelsize':9.2,'axes.titlesize':10.2,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7,'axes.linewidth':.8,'lines.linewidth':1.35,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.major.size':4,'ytick.major.size':4,'xtick.minor.size':2,'ytick.minor.size':2,'savefig.dpi':550,'figure.dpi':170,'pdf.fonttype':42,'ps.fonttype':42,'legend.frameon':True,'legend.facecolor':'white','legend.framealpha':.86,'legend.edgecolor':'none'})
BLUE='#0B3C6D';RED='#D62728';GREEN='#2CA02C'
colors={.2:BLUE,1.:RED,10.:GREEN}; mc={'M2':RED,'M3':BLUE};styles={'M2':'-','M3':'--'};markers={'M2':'o','M3':'^'}
def save(f,name):
    for ext in ['pdf','png']:f.savefig(O/f'{name}.{ext}',bbox_inches='tight')
    plt.close(f)
def panel(ax,label):
    ax.text(-.14,1.025,f'({label})',transform=ax.transAxes,fontsize=10.7,fontweight='bold',ha='left',va='bottom',clip_on=False)
def yfmt(ax,n=5):
    ax.yaxis.set_major_locator(MaxNLocator(nbins=n));ax.minorticks_on()
def scan(axes,name):
    s=pd.read_csv(D/'fig6_percentiles.csv')
    fig,axs=plt.subplots(len(axes),3,figsize=(7.3,2.4*len(axes)+.38),layout='constrained',squeeze=False)
    for i,a in enumerate(axes):
        h=s[s.axis.eq(a)]
        for t in h.target_R.unique():
            for m in ['M2','M3']:
                g=h[h.target_R.eq(t)&h.method.eq(m)].sort_values('x')
                x=g.x.to_numpy(); c=colors[t] if len(axes)==3 else mc[m]
                for j,metric in enumerate(['angle','log_error','admissible']):
                    ax=axs[i,j]
                    if metric=='admissible': y=100*g.admissible_fraction
                    else: y=g[metric+'_median']
                    ax.plot(x,y,ls=styles[m],marker=markers[m],ms=3,c=c,alpha=.95)
                    if metric!='admissible':
                        lo=g[metric+'_q10'];hi=g[metric+'_q90']
                        ax.fill_between(x,lo,hi,color=c,alpha=.10)
                        # show singleton quantile bands/segments as whiskers
                        ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt='none',ecolor=c,alpha=.30,elinewidth=.65,capsize=1.2)
        for j,ax in enumerate(axs[i]):
            if a in ['M','T','T_M1']:ax.set_xscale('log')
            vals=np.sort(h.x.unique())
            # exact log grid labels, avoid neighboring ticks 3 and 4 crowding
            use=vals if a in ['N','N_M1'] else vals[~np.isin(vals,[4,15])]
            ax.set_xticks(use);ax.set_xticklabels([str(int(t)) for t in use],fontsize=7.2)
            ax.set_xlabel({'M':r'Trajectories $M$','N':r'Dimension $N$','N_M1':r'Dimension $N$','T':r'Training horizon $T_{\rm train}$','T_M1':r'Training horizon $T_{\rm train}$'}[a])
            ax.set_ylabel(['Plane error (deg)',r'$E_{R_A}$','Admissible (%)'][j])
            yfmt(ax,4)
            if j==0:ax.set_ylim(-2,92)
            elif j==1: ax.axhline(np.log10(2),ls=':',c='.4',lw=.85);ax.set_ylim(bottom=0)
            else:ax.set_ylim(-3,103)
            panel(ax,chr(97+3*i+j))
    if len(axes)==3:
        handles=[Line2D([0],[0],color=colors[t],lw=2,label=rf'$R_{{A,\mathrm{{ref}}}}\simeq{t:g}$') for t in colors]
        handles += [Line2D([0],[0],color='.22',ls=styles[m],marker=markers[m],ms=3,label=m) for m in styles]
    else:handles=[Line2D([0],[0],color=mc[m],ls=styles[m],marker=markers[m],ms=3,label=m) for m in styles]
    fig.legend(handles=handles,ncol=len(handles),loc='outside upper center')
    save(fig,name)
scan(['M','N','T'],'Figure6_revised_10_90')
scan(['N_M1','T_M1'],'FigureS1_single_trajectory_10_90')
# Full-operator reference (original grey comparison) separately, same intermediate regime.
s=pd.read_csv(D/'fig6_percentiles.csv')
f,axs=plt.subplots(1,3,figsize=(7.3,2.5),layout='constrained')
for i,(ax,a) in enumerate(zip(axs,['M','N','T'])):
    g=s[s.axis.eq(a)&s.target_R.eq(1)&s.method.eq('M2')].sort_values('x')
    ax.plot(g.x,g.operator_error_F_median,c='.25',marker='o',ms=3)
    ax.fill_between(g.x,g.operator_error_F_q10,g.operator_error_F_q90,color='.25',alpha=.15)
    if a!='N':ax.set_xscale('log')
    ax.set_xlabel({'M':r'Trajectories $M$','N':r'Dimension $N$','T':r'Training horizon $T_{\rm train}$'}[a]);yfmt(ax,4);panel(ax,chr(97+i))
axs[0].set_ylabel('Relative full-operator error')
save(f,'Figure6_full_operator_reference')
# Supplementary extension: distinct fresh noise draws, no mixing with archived S2.
s=pd.read_csv(D/'table_s2_near_threshold_percentiles.csv')
f,axs=plt.subplots(1,3,figsize=(7.3,2.7),layout='constrained')
for m in ['M2','M3']:
    g=s[s.method.eq(m)].sort_values('R_target');x=g.R_target
    for j,(ax,metric) in enumerate(zip(axs,['angle','log_error','admissible'])):
        y=g[metric+'_median'] if j<2 else 100*g.admissible_fraction
        ax.plot(x,y,color=mc[m],ls=styles[m],marker=markers[m],ms=4,label=m)
        if j<2:ax.errorbar(x,y,yerr=[y-g[metric+'_q10'],g[metric+'_q90']-y],fmt='none',ecolor=mc[m],capsize=2,lw=.8)
for j,ax in enumerate(axs):
    ax.axvline(1,color='.45',ls=':',lw=.8); ax.set_xlabel(r'Planted $R_A$');ax.set_ylabel(['Plane error (deg)',r'$E_{R_A}$','Admissible (%)'][j]);yfmt(ax,4);panel(ax,chr(97+j))
axs[0].set_ylim(0,90);axs[2].set_ylim(0,105);axs[0].legend()
save(f,'FigureS2_near_threshold_extension')
# Empirical class changes: equal-person means and paired 95% intervals.
s=pd.read_csv(D/'spectral_cohort.csv')
f,axs=plt.subplots(2,3,figsize=(7.3,4.6),layout='constrained')
for i,ds in enumerate(['EHG','EEG']):
    for j,(m,lab) in enumerate([('delta','Normalized splitting $\\Delta$'),('gamma_slow',r'Slowest decay rate (s$^{-1}$)'),('complex_pct','Complex pairs (pp)')]):
        ax=axs[i,j];q=s[s.dataset.eq(ds)&s.screen.eq('source')]
        for k,method in enumerate(['M2','M3']):
            r=q[q.method.eq(method)].iloc[0]; y=r[m+'_contrast'];lo=r[m+'_contrast_lo'];hi=r[m+'_contrast_hi']
            ax.errorbar(y,k,xerr=[[y-lo],[hi-y]],marker=markers[method],c=mc[method],ms=6,capsize=3,lw=1.1)
        ax.axvline(0,color='.5',ls=':',lw=.8);ax.set_yticks([0,1],['M2','M3'] if j==0 else ['','']);ax.set_ylim(-.55,1.55);ax.invert_yaxis()
        ax.set_xlabel(lab);ax.xaxis.set_major_locator(MaxNLocator(4));panel(ax,chr(97+3*i+j))
        if j==0:ax.set_title(f'{ds} ({int(q.n_people.iloc[0])} people)',loc='center')
save(f,'Figure_spectral_class_contrasts')
# Source for current factor traces, using the saved absolute window diagnostics.
for ds in ['EHG','EEG']:
    d=pd.read_csv(D/f'{ds}_representative.csv')
    fig,axs=plt.subplots(3,1,figsize=(6.8,6.1),sharex=True,layout='constrained')
    for j,(ax,col) in enumerate(zip(axs,['R_A','K','Kc'])):
        if ds=='EEG':ax.axvspan(0,40,color='.9',zorder=-3);ax.axvline(0,color='.4',ls='--',lw=.8);ax.axvline(40,color='.4',ls='--',lw=.8)
        for m in ['M2','M3']:
            g=d[d.method.eq(m)].sort_values('time_end_s');x=g.time_end_s/(60 if ds=='EHG' else 1);y=g[col].where(g[col].gt(0))
            ax.plot(x,y,color=mc[m],lw=1.0,label=m,marker='.',ms=1.5)
            if ds=='EEG' and j==0:
                over=y.gt(5);ax.scatter(x[over],np.full(over.sum(),4.85),marker='^',color=mc[m],zorder=5)
                for xx,yy in zip(x[over],y[over]):
                    ax.text(.99,.93,f'{m}: {yy:.2f} at {xx:+g} s',ha='right',va='top',transform=ax.transAxes,fontsize=8,color=mc[m])
        if j==0:
            ax.axhline(1,color='.4',ls='--',lw=.8);ax.set_ylim(bottom=0,top=5 if ds=='EEG' else None)
        else:ax.set_yscale('log')
        ax.set_ylabel([r'$R_A$',r'$K$',r'$K_c(\Delta)$'][j]);panel(ax,chr(97+j))
    axs[0].legend(ncol=2,loc='upper left');axs[-1].set_xlabel('Window end (min)' if ds=='EHG' else 'Window end relative to seizure onset (s)')
    save(fig,f'Figure_{ds}_factor_traces')
