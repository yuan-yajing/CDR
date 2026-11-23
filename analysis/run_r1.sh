#!/usr/bin/env bash
# Revision analyses after the tail-dependence fit (script 130): reversal scenarios, pilot metrics, finite-M test,
# registry rules, uncertainty ensemble. Run from analysis/ with PY pointing to the Python interpreter.
set -e
PY=${PY:-python}
export PILOT_HAZARD=cox_floor
$PY -X utf8 -W ignore 131_annual_engine.py indep t_phi0 g_phi0 t_phi0_nosig g_phi0_nosig g_phi0_single g_phi09 g_phi1 t_phi1
$PY -X utf8 -W ignore 132_pilot_metrics.py
$PY -X utf8 -W ignore 135_finite_M.py
$PY -X utf8 -W ignore 138_registry_rule_sim.py
$PY -X utf8 -W ignore 137_ensemble.py 96
echo "run_r1 finished"
