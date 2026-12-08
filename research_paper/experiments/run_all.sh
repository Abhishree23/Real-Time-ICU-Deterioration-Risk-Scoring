#!/usr/bin/env bash
# Runs the complete streaming experiment suite sequentially.
# Usage: run_all.sh <project_copy_dir> <runs_out_dir> <extra_pythonpath_with_psutil>
# Requires a running Kafka broker on 127.0.0.1:9092 with the three project topics.
set -u
WORK="$1"; OUT="$2"; LIBS="$3"
PY=/c/Users/abhis/Kafka-Healthcare-Risk-Prediction/.venv/Scripts/python.exe
HARNESS=/c/Users/abhis/Kafka-Healthcare-Risk-Prediction/research_paper/experiments/stream_benchmark.py
cd "$WORK"
run() {  # name patients trigger duration drain
  echo "[$(date +%H:%M:%S)] START $1 (N=$2, trigger=$3 s, duration=$4 s)"
  PYTHONPATH="$LIBS" SPARK_LOCAL_IP=127.0.0.1 PYTHONIOENCODING=utf-8 \
    timeout $(( $4 + $5 + 600 )) "$PY" -u "$HARNESS" --name "$1" --patients "$2" --trigger "$3" \
    --duration "$4" --drain "$5" --out "$OUT" > "$OUT/$1.log" 2>&1
  echo "[$(date +%H:%M:%S)] END $1 exit=$? meta=$(test -f "$OUT/$1/meta.json" && echo ok || echo MISSING)"
  sleep 10
}
mkdir -p "$OUT"
# Main run: ML evaluation dataset + steady-state performance at the default configuration
run main_n100_t5   100  5 1800 60
# Trigger-interval sweep (N = 100)
run trig_n100_t2   100  2  240 60
run trig_n100_t10  100 10  240 60
run trig_n100_t15  100 15  240 60
# Load sweep (trigger = 5 s)
run load_n25_t5     25  5  240 60
run load_n50_t5     50  5  240 60
run load_n200_t5   200  5  240 60
run load_n400_t5   400  5  240 60
echo "[$(date +%H:%M:%S)] ALL DONE"
