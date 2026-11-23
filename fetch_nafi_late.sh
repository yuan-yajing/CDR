#!/usr/bin/env bash
# NAFI（北澳火灾信息，Charles Darwin University）250 m MODIS 火场历史产品。
# 方案 §4.1：Geoscience Australia 的火场数据不含北领地，北领地由 NAFI 补。
# NAFI 没有直接提供逐年火场的下载，只有累计产品「2000–Y 年的火灾频次」与「最后一次过火年份」，
# 逐年过火由相邻年份的累计产品相减得到（2010–2025），见 analysis/63_nafi_annual.py。
# 断点续传、按 Content-Length 校验，未完成的文件反复续传直到完整。
cd "$(dirname "$0")/nafi" || exit 1
B="https://firenorth.org.au/nafi3/"
LOG=../nafi_dl_late.log
: > "$LOG"
while read -r p; do
  f=$(basename "$p" | sed 's/ /_/g')
  u="$B$(echo "$p" | sed 's/ /%20/g')"
  size=$(curl -sI --max-time 60 "$u" | grep -i content-length | awk '{print $2}' | tr -d '\r')
  for k in $(seq 1 30); do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    [ -n "$size" ] && [ "$have" = "$size" ] && break
    # 需要代理时设置 HTTPS_PROXY / HTTP_PROXY 环境变量（curl 自动读取）
    curl -s -L --max-time 900 -C - -o "$f" "$u"
    sleep 3
  done
  have=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$have" = "$size" ] && unzip -tq "$f" >/dev/null 2>&1; then st=OK; else st=FAIL; fi
  echo "$(date +%m-%d_%H:%M) $st $have/$size $f" >> "$LOG"
done < list_late.txt
echo "NAFI_DONE $(date +%m-%d_%H:%M)" >> "$LOG"
