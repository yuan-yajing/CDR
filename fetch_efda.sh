#!/usr/bin/env bash
# EFDA 并行下载，带体积校验的续传循环。
# Zenodo 会中途掐连接，普通 --retry 不认这类断流，故外层用 while 循环比对目标体积。
cd "$(dirname "$0")" || exit 1

FILES="czechia.zip slovenia.zip austria.zip slovakia.zip switzerland.zip portugal.zip"

grab() {
  local f="$1"
  local want
  want=$(node -e "const m=require('./efda_meta.json');const x=m.files.find(y=>y.key==='$f');console.log(x?x.size:0)")
  local url
  url=$(node geturl.js "$f") || return 1

  for attempt in $(seq 1 60); do
    local have
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$have" -ge "$want" ] 2>/dev/null; then
      echo "$(date +%H:%M:%S) $f 完成 ($have/$want)"
      return 0
    fi
    curl -sL --max-time 3600 --retry 10 --retry-delay 10 --retry-all-errors \
         -C - "$url" -o "$f"
    sleep 5
  done
  echo "$(date +%H:%M:%S) $f 放弃"
  return 1
}

for f in $FILES; do grab "$f" & done
wait

echo "EFDA_ALL_DONE $(date +%H:%M:%S)"
for f in $FILES; do
  have=$(stat -c %s "$f" 2>/dev/null || echo 0)
  want=$(node -e "const m=require('./efda_meta.json');const x=m.files.find(y=>y.key==='$f');console.log(x?x.size:0)")
  printf "%8.1f / %8.1f MB  %s\n" "$(awk -v v=$have 'BEGIN{print v/1048576}')" "$(awk -v v=$want 'BEGIN{print v/1048576}')" "$f"
done
