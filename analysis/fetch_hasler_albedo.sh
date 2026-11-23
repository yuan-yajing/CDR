#!/usr/bin/env bash
# Hasler et al. 2024（Nat Commun 15:2275）反照率数据，Harvard Dataverse doi:10.7910/DVN/G17RXL。
# Dataverse 下载重定向到 AWS S3（签名链接 1 小时有效）；需要代理时设置 HTTPS_PROXY / HTTP_PROXY 环境变量。可续传。
cd "$(dirname "$0")" || exit 1
D="../albedo_hasler"
mkdir -p "$D"
get() {   # id 文件名 大小
  local id=$1 name=$2 size=$3
  for try in 1 2 3 4 5 6 7 8; do
    have=$( [ -f "$D/$name" ] && stat -c %s "$D/$name" || echo 0 )
    [ "$have" -ge "$size" ] && { echo "OK $name $have"; return 0; }
    url=$(curl -s -m 60 -o /dev/null -w "%{redirect_url}" "https://dataverse.harvard.edu/api/access/datafile/$id")
    [ -z "$url" ] && { sleep 10; continue; }
    curl -s -m 3000 -C - -o "$D/$name" "$url"
  done
  echo "FAIL $name"
}
get 13600569 README.docx 16671
get 13600417 AlbedoRadiativeForcing.tif 1066118000
get 13600919 NetClimateImpact.tif 1716316178
get 13600418 AlbedoRadiativeForcing_MinimumValue.tif 1065689856
get 13600419 AlbedoRadiativeForcing_MaximumValue.tif 1069693290
echo ALLDONE
