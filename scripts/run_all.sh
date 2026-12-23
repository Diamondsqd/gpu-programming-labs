#!/usr/bin/env bash
# Собирает и запускает все пять заданий, сохраняет логи, графики и сводку в results/.
#
#   ./scripts/run_all.sh            полный прогон
#   QUICK=1 ./scripts/run_all.sh    быстрая проверка (маленькие размеры), для отладки
#   RUNS=5 ./scripts/run_all.sh     число повторных запусков заданий 1-3 (по умолчанию 3)
#   RESULTS_DIR=results-intel ./scripts/run_all.sh   сохранить результаты в другой каталог
#
# Выбор устройства (если в системе несколько платформ/видеокарт):
#   OPENCL_PLATFORM=NVIDIA OPENCL_DEVICE=RTX ./scripts/run_all.sh
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
# каталог результатов (по умолчанию results/)
OUT="${RESULTS_DIR:-$ROOT/results}"
case "$OUT" in /*|[A-Za-z]:*) ;; *) OUT="$ROOT/$OUT" ;; esac
QUICK="${QUICK:-0}"
RUNS="${RUNS:-3}"
mkdir -p "$OUT" "$OUT/tmp" "$ROOT/build"

# на Windows у программ суффикс .exe
EXE=""; IS_WINDOWS=0
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXE=".exe"; IS_WINDOWS=1 ;; esac
PY="$(command -v python3 || command -v python || true)"
# путь в виде, понятном python.exe на Windows
winpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }

# оборудование
echo "== сборка утилиты list-devices"
g++ -O2 tools/list-devices.cc -lOpenCL -o "$ROOT/build/list-devices$EXE" > "$OUT/tmp/make-list-devices.log" 2>&1 \
  || echo "!! не удалось собрать list-devices (нет OpenCL?), см. results/tmp/make-list-devices.log"
{
  echo "date: $(date -Is 2>/dev/null || date)"
  echo "system: $(uname -srm)"
  echo "compiler: $(g++ --version | head -1)"
  echo "OPENCL_PLATFORM=${OPENCL_PLATFORM:-} OPENCL_DEVICE=${OPENCL_DEVICE:-}"
  echo
  if [ "$IS_WINDOWS" = 1 ]; then
    echo "--- CPU / видеокарты (Windows) ---"
    powershell.exe -NoProfile -Command "Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed; Get-CimInstance Win32_VideoController | Format-List Name,DriverVersion,AdapterRAM" 2>/dev/null | tr -d '\r' \
      || echo "(powershell недоступен)"
  else
    lscpu | grep -E "Model name|^CPU\(s\)|Thread|MHz|L3" || true
  fi
  echo; echo "--- устройства OpenCL ---"
  "$ROOT/build/list-devices$EXE" 2>&1 || echo "list-devices не запустился"
} > "$OUT/system.txt"
cat "$OUT/system.txt"

# сборка
for d in super-boring-task reduce-scan filter ray-tracing sph; do
  echo "== make $d"
  make -C "$d" > "$OUT/tmp/make-$d.log" 2>&1 || { echo "!! сборка $d не удалась, см. results/tmp/make-$d.log"; }
done

# sph нужен дисплей: на Linux без него используется xvfb-run
with_display() {
  if [ -z "${DISPLAY:-}" ] && command -v xvfb-run >/dev/null 2>&1; then
    xvfb-run -a -s "-screen 0 800x600x24" "$@"
  else
    "$@"
  fi
}

# задания 1-3
run_table() {   # run_table <каталог> <имя бинарника>
  local dir="$1" bin="$2" log="$OUT/$2.txt"
  [ -x "$dir/build/$bin$EXE" ] || { echo "нет $dir/build/$bin$EXE, пропускаю"; return; }
  : > "$log"
  for i in $(seq 1 "$RUNS"); do
    echo "== $bin, запуск $i/$RUNS"
    echo "### запуск $i" >> "$log"
    (cd "$dir/build" && "./$bin$EXE") >> "$log" 2>&1 || echo "!! $bin завершился с ошибкой (см. $log)"
  done
}
run_table "$ROOT/super-boring-task" super-boring-task
run_table "$ROOT/reduce-scan" reduce-scan
run_table "$ROOT/filter" filter

# трассировка лучей
to_png() { "$PY" - "$(winpath "$1")" "$(winpath "$2")" <<'PY' 2>/dev/null || cp "$1" "${2%.png}.ppm"
import sys
from PIL import Image
Image.open(sys.argv[1]).save(sys.argv[2])
PY
}
RT="$ROOT/ray-tracing/build/ray-tracing$EXE"
if [ -x "$RT" ]; then
  if [ "$QUICK" = 1 ]; then RT_ARGS="600 400 3"; else RT_ARGS="600 400 60"; fi
  for v in cpu gpu; do
    echo "== ray-tracing $v"
    rm -f "$OUT/tmp/out.ppm"
    (cd "$OUT/tmp" && "$RT" $v $RT_ARGS) > "$OUT/ray-tracing-$v.txt" 2>&1 || echo "!! ray-tracing $v: ошибка"
    [ -f "$OUT/tmp/out.ppm" ] && to_png "$OUT/tmp/out.ppm" "$OUT/ray-tracing-$v.png"
  done
fi

# SPH
SPH="$ROOT/sph/build/sph$EXE"
if [ -x "$SPH" ]; then
  FR=200; [ "$QUICK" = 1 ] && FR=20
  for v in cpu gpu; do
    echo "== sph $v"
    (cd "$OUT/tmp" && with_display "$SPH" $v 340 $FR) > "$OUT/sph-$v.txt" 2>&1 || echo "!! sph $v: ошибка"
  done
fi

# замеры для графиков
if [ -n "$PY" ] && "$PY" -c "import matplotlib" 2>/dev/null; then
  if [ "$QUICK" = 1 ]; then
    RT_SIZES="60x40 120x80"; RT_STEPS=2; SPH_N="340 1000"; SPH_F=10
  else
    RT_SIZES="150x100 300x200 600x400 900x600 1200x800"; RT_STEPS=5
    SPH_N="340 1000 2000 4000 8000 16000"; SPH_F=60
  fi
  echo "== benchmark ray-tracing"
  (cd "$OUT/tmp" && "$PY" "$(winpath "$ROOT/tools/benchmark.py")" rt --binary "$(winpath "$RT")" --sizes $RT_SIZES \
      --steps $RT_STEPS --prefix "$(winpath "$OUT/ray-tracing-benchmark")") > "$OUT/tmp/bench-rt.log" 2>&1 \
      || echo "!! benchmark rt: ошибка, см. results/tmp/bench-rt.log"
  echo "== benchmark sph"
  (cd "$OUT/tmp" && "$PY" "$(winpath "$ROOT/tools/benchmark.py")" sph --binary "$(winpath "$SPH")" --particles $SPH_N \
      --frames $SPH_F --prefix "$(winpath "$OUT/sph-benchmark")") > "$OUT/tmp/bench-sph.log" 2>&1 \
      || echo "!! benchmark sph: ошибка, см. results/tmp/bench-sph.log"
else
  echo "!! не найден python с matplotlib, графики не построены (см. README)"
fi

# сводка
{
  echo "# Результаты запуска"; echo
  echo '```'; cat "$OUT/system.txt"; echo '```'; echo
  for p in super-boring-task reduce-scan filter; do
    [ -f "$OUT/$p.txt" ] && { echo "## $p (последний запуск)"; echo '```'
      awk '/^### запуск/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$OUT/$p.txt"; echo '```'; echo; }
  done
  for b in ray-tracing-benchmark sph-benchmark; do
    [ -f "$OUT/$b.md" ] && { echo "## $b"; cat "$OUT/$b.md"; echo; echo "![$b]($b.png)"; echo; }
  done
  for v in cpu gpu; do [ -f "$OUT/ray-tracing-$v.png" ] && echo "![ray-tracing $v](ray-tracing-$v.png)"; done
} > "$OUT/SUMMARY.md"
echo; echo "Готово. Результаты: $OUT (сводка: $OUT/SUMMARY.md)"
