#!/usr/bin/env bash
# Anderegg/Chegwidden 三因子数据（5.36 GB 单文件），带体积校验的续传循环
cd "$(dirname "$0")" || exit 1
mkdir -p anderegg

WANT=$(node -e "const m=require('./anderegg_meta.json');console.log(m.files[0].size)")
URL=$(node -e "const m=require('./anderegg_meta.json');console.log(m.files[0].links.self)")
OUT="anderegg/forest-risks-archive-v1.0.zip"

for i in $(seq 1 120); do
  HAVE=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
  if [ "$HAVE" -ge "$WANT" ] 2>/dev/null; then
    echo "$(date +%H:%M:%S) 完成 $HAVE/$WANT"
    exit 0
  fi
  echo "$(date +%H:%M:%S) 尝试 $i: $HAVE/$WANT ($(awk -v h=$HAVE -v w=$WANT 'BEGIN{printf "%.1f", 100*h/w}')%)"
  curl -sL --max-time 3600 --retry 10 --retry-delay 10 --retry-all-errors \
       -C - "$URL" -o "$OUT"
  sleep 5
done
echo "放弃"
