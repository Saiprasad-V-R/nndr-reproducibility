# Figure 6 repeated-noise experiment

The archived implementation is retained under source/. The actual repeated-run entry point is run_pilot.py.

To regenerate all 92 conditions (including the 17 single-trajectory settings) and the near-threshold experiment:

    python run_pilot.py --replicates 20 --full-fig6 --full-table --output results

The archived single-realisation run.py is a dependency, not the repeated-run entry point. The reference operator and calibrated kappa grid are retained. Use a clean output directory. The archive includes the existing trial-level outputs in ../analysis/data. The final summaries use empirical 10th, 50th and 90th percentiles, not confidence intervals.

The relative ridge grid has eleven values from 1e-6 to 1e-1. The first approximately 80% of each trajectory's transitions are used for fitting, with the remaining transitions used to select the relative regularization parameter by one-step squared prediction error. The operator is refitted on all transitions after selection.
