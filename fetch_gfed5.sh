#!/usr/bin/env bash
# GFED5 燃烧面积（Zenodo 7668424，CC-BY-4.0，约 270 MB）
# 带体积校验的续传循环，Zenodo 会中途掐连接
cd "$(dirname "$0")" || exit 1
mkdir -p gfed5

while read -r URL KEY; do
  [ -z "$KEY" ] && continue
  WANT=$(node -e "const m=require('./gfed5_meta.json');const f=m.files.find(x=>x.key==='$KEY');console.log(f?f.size:0)")
  (
    for i in $(seq 1 40); do
      HAVE=$(stat -c %s "gfed5/$KEY" 2>/dev/null || echo 0)
      if [ "$HAVE" -ge "$WANT" ] 2>/dev/null; then
        echo "$(date +%H:%M:%S) $KEY 完成 ($HAVE/$WANT)"
        exit 0
      fi
      curl -sL --max-time 3600 --retry 10 --retry-delay 10 --retry-all-errors \
           --speed-time 120 --speed-limit 2048 -C - "$URL" -o "gfed5/$KEY"
      sleep 5
    done
    echo "$(date +%H:%M:%S) $KEY 放弃"
  ) &
done < gfed5_urls.txt

wait
echo "GFED5_DONE $(date +%H:%M:%S)"
ls -la gfed5/ | awk 'NR>3 {printf "%9.1f MB  %s\n", $5/1e6, $9}'
