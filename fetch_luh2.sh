#!/usr/bin/env bash
# LUH2 v2f：三情景的 transitions（土地利用转移速率 = 逆转危险率的驱动量）
# IMAGE=SSP1-2.6(低) / MESSAGE=SSP2-4.5(中) / MAGPIE=SSP5-8.5(高)，对应计划 §4.3 三情景
cd "$(dirname "$0")" || exit 1
mkdir -p luh2

B="https://luh.umd.edu/LUH2/LUH2_v2f"
P="multiple-transitions_input4MIPs_landState_ScenarioMIP_UofMD"

declare -A S=(
  ["IMAGE"]="IMAGE-ssp126"
  ["MESSAGE"]="MESSAGE-ssp245"
  ["MAGPIE"]="MAGPIE-ssp585"
)

for dir in "${!S[@]}"; do
  tag="${S[$dir]}"
  f="${P}-${tag}-2-1-f_gn_2015-2100.nc"
  curl -sL --max-time 10800 --retry 5 --retry-delay 10 -C - \
    "$B/$dir/$f" -o "luh2/transitions_${tag}.nc" &
done

wait
echo "LUH2_DONE $(date +%H:%M:%S)"
ls -la luh2/ | awk '{printf "%8.2f GB  %s\n", $5/1073741824, $9}'
