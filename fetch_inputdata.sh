#!/usr/bin/env bash
# figshare 返回 202 时表示正在服务端打包，需轮询重试
cd "$(dirname "$0")" || exit 1
mkdir -p figshare_inputdata
URL="https://figshare.com/ndownloader/articles/27988190/versions/1"
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
OUT="figshare_inputdata/figshare_27988190.zip"

for i in $(seq 1 40); do
  CODE=$(curl -sL --max-time 900 -A "$UA" -C - "$URL" -o "$OUT" -w "%{http_code}")
  SZ=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
  echo "$(date +%H:%M:%S) 尝试 $i: HTTP $CODE, $SZ bytes"
  if [ "$CODE" = "200" ] && [ "$SZ" -gt 10000 ]; then
    echo "FIGSHARE_DONE $SZ bytes"
    exit 0
  fi
  sleep 60
done
echo "FIGSHARE_GAVEUP"
