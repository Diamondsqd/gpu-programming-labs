#!/usr/bin/env bash
# Сравнение двух способов копирования данных host <-> device на заданиях 1-3:
#   map   - cl::Buffer(queue, begin, end) и cl::copy (копирование через отображаемую память)
#   write - clEnqueueWriteBuffer / clEnqueueReadBuffer напрямую из памяти программы (по умолчанию)
#
#   ./scripts/copy_experiment.sh
#   PLATFORMS="NVIDIA Intel" RUNS=3 ./scripts/copy_experiment.sh
#   PROGRAMS="reduce-scan filter" ./scripts/copy_experiment.sh
# Результат: results/copy-experiment.txt
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
OUT="${RESULTS_DIR:-$ROOT/results}"
case "$OUT" in /*|[A-Za-z]:*) ;; *) OUT="$ROOT/$OUT" ;; esac
PLATFORMS="${PLATFORMS:-NVIDIA Intel}"
PROGRAMS="${PROGRAMS:-super-boring-task reduce-scan filter}"
RUNS="${RUNS:-3}"
EXE=""
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXE=".exe" ;; esac
mkdir -p "$OUT"
LOG="$OUT/copy-experiment.txt"
: > "$LOG"
for d in $PROGRAMS; do
  make -C "$d" > /dev/null 2>&1 || echo "!! сборка $d не удалась"
done
for p in $PLATFORMS; do
  for m in map write; do
    for d in $PROGRAMS; do
      for i in $(seq 1 "$RUNS"); do
        echo "=== platform=$p copy=$m program=$d run=$i" | tee -a "$LOG"
        (cd "$d/build" && OPENCL_PLATFORM="$p" OPENCL_COPY="$m" "./$d$EXE") 2>&1 \
          | tr -d '\r' | grep -E "Device name|function|times|reduce|scan|filter|rror|Bad" | tee -a "$LOG"
      done
    done
  done
done
echo; echo "Готово: $LOG"
