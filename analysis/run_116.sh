cd "$(dirname "$0")" || exit 1
export PYTHONIOENCODING=utf-8
PY="${PY:-python}"
"$PY" 116_multi_region.py > out/log_116.txt 2>&1
echo EXIT $? >> out/log_116.txt
