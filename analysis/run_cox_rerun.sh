#!/usr/bin/env bash
# 2026-11-15：试点危险率改为 Cox 后，依次重算依赖试点模型的脚本（日志在 log/rerun_*.log，状态在 log/rerun_status.log）
cd "$(dirname "$0")" || exit 1
PY="${PY:-python}"
export PYTHONIOENCODING=utf-8 PILOT_HAZARD=cox_floor
: > log/rerun_status.log
for s in 90_plan_portfolio_west 93_protocol_vs_framework 97_h3_h3b_h6 98_validation_tiers 100_scenario_optimum \
         102_registry_pool_retro fig_results_compute 103_applications "104_uncertainty_bootstrap 200"; do
  t0=$(date +%s)
  set -- $s; [ -f out/wu/uncertainty_draws.csv ] && [ "$1" = 104_uncertainty_bootstrap ] && mv out/wu/uncertainty_draws.csv out/wu/uncertainty_draws_cox_nofloor.csv; "$PY" "$1.py" $2 > "log/rerun_$1.log" 2>&1
  echo "$s  $(( ($(date +%s) - t0) / 60 )) min  exit $?" >> log/rerun_status.log
done
echo "ALL DONE" >> log/rerun_status.log
