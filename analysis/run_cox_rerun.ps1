# 2026-11-15：试点危险率改为 Cox 后，依次重算依赖试点模型的脚本（日志在 log\rerun_*.log）
$py = if ($env:PY) { $env:PY } else { "python" }
$env:PYTHONIOENCODING = "utf-8"
$env:PILOT_HAZARD = "cox"
foreach ($s in "90_plan_portfolio_west.py", "93_protocol_vs_framework.py", "97_h3_h3b_h6.py", "98_validation_tiers.py",
               "100_scenario_optimum.py", "101_cell_brier.py", "102_registry_pool_retro.py", "fig_results_compute.py", "103_applications.py") {
    $t0 = Get-Date
    & $py $s *> ("log\rerun_" + ($s -replace "\.py$", "") + ".log")
    "{0}  {1:N1} min  exit {2}" -f $s, ((Get-Date) - $t0).TotalMinutes, $LASTEXITCODE | Out-File -Append -Encoding utf8 log\rerun_status.log
}
"ALL DONE" | Out-File -Append -Encoding utf8 log\rerun_status.log
