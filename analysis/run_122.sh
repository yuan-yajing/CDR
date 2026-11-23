cd "$(dirname "$0")" || exit 1
export PYTHONIOENCODING=utf-8
PY="${PY:-python}"
"$PY" 122_scale_60k.py > out/log_122.txt 2>&1
echo "EXIT $?" >> out/log_122.txt
