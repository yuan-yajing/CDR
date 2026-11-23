#!/usr/bin/env bash
# 等 AIM SSP3-7.0 下载完成后：117a（危险率）→ 117（五区 × 1000，加入土地利用）
cd "$(dirname "$0")" || exit 1
export PYTHONIOENCODING=utf-8
PY="${PY:-python}"
for i in $(seq 1 1440); do
  grep -q "^DONE\|^INCOMPLETE" out/log_fetch_aim.txt 2>/dev/null && break
  sleep 10
done
if grep -q "^DONE" out/log_fetch_aim.txt; then
  "$PY" 117a_luh2_ssp370.py > out/log_117a.txt 2>&1
  echo "EXIT117a $?" >> out/log_117a.txt
fi
"$PY" 117_multi_region_landuse.py > out/log_117.txt 2>&1
echo "EXIT $?" >> out/log_117.txt
