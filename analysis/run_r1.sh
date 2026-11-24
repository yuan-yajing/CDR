#!/usr/bin/env bash
# Revision analyses after the tail-dependence fit (script 130): threshold calibration for persistent shocks (130b),
# posterior of the persistence phi (140), reversal scenarios (131), the posterior-predictive set (140 mix), pilot
# metrics, finite-M test, registry rules, uncertainty ensemble. Run from analysis/ with PY pointing to the Python
# interpreter.
set -e
PY=${PY:-python}
export PILOT_HAZARD=cox_floor
$PY -X utf8 -W ignore 130b_persistence_tables.py
$PY -X utf8 -W ignore 140_phi_posterior.py like
$PY -X utf8 -W ignore 131_annual_engine.py indep t_phi0 g_phi0 t_phi0_nosig g_phi0_nosig g_phi0_single g_phi09 g_phi1 t_phi1 \
    t_phi0.3_ann t_phi0.5_ann t_phi0.7_ann t_phi0.8_ann t_phi0.9_ann t_phi0.95_ann g_phi0.9_ann
$PY -X utf8 -W ignore 140_phi_posterior.py mix
$PY -X utf8 -W ignore 132_pilot_metrics.py
$PY -X utf8 -W ignore 135_finite_M.py
$PY -X utf8 -W ignore 138_registry_rule_sim.py
$PY -X utf8 -W ignore 137_ensemble.py 96
echo "run_r1 finished"
