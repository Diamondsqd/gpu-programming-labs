# Лабораторные работы по программированию видеокарт (OpenCL)

Пять лабораторных работ на OpenCL. В каждой папке лежит шаблон задания с моей реализацией.

| Папка | Задание |
|---|---|
| `super-boring-task` | умножение матрицы на вектор и матрицы на матрицу |
| `reduce-scan` | редукция и сканирование |
| `filter` | упаковка потока данных |
| `ray-tracing` | трассировка лучей |
| `sph` | гидродинамика сглаженных частиц |

Замеры на NVIDIA GeForce RTX 3050 Ti Laptop и Intel UHD Graphics и выводы описаны в отчёте
[docs/REPORT.md](docs/REPORT.md). Логи и графики запусков лежат в [results-nvidia](results-nvidia)
и [results-intel](results-intel).

## Сборка и запуск

Нужны g++ с OpenMP, заголовки и библиотека OpenCL, драйвер видеокарты. Для `ray-tracing` ещё libtheora,
для `sph` ещё freeglut и glew. В Ubuntu:

```
sudo apt install build-essential pkg-config opencl-headers ocl-icd-opencl-dev clinfo \
     libtheora-dev libogg-dev freeglut3-dev libglew-dev libglu1-mesa-dev xvfb \
     python3-matplotlib python3-pil
```

Установка на Windows описана в [docs/WINDOWS.md](docs/WINDOWS.md).

Задания собираются как в условии:

```
cd super-boring-task
make
./build/super-boring-task
```

Если на компьютере несколько видеокарт, нужную можно выбрать по части названия:

```
OPENCL_PLATFORM=NVIDIA OPENCL_DEVICE=RTX ./build/filter
```

Все задания сразу (логи, графики и сводка попадают в `results/`):

```
./scripts/run_all.sh
```

С `QUICK=1` скрипт работает на маленьких размерах, это нужно для проверки. Список доступных устройств
выводит `tools/list-devices.cc`.

`ray-tracing` и `sph` принимают размер задачи, это использует `tools/benchmark.py`:

```
./ray-tracing/build/ray-tracing [cpu|gpu] [ширина высота [число кадров]]
./sph/build/sph [cpu|gpu] [число частиц [число кадров]]
python3 tools/benchmark.py rt  --binary ray-tracing/build/ray-tracing
python3 tools/benchmark.py sph --binary sph/build/sph
```

## Изменения в шаблонах

- После запуска ядра добавлен `queue.finish()`, иначе колонка «OpenCL kernel» показывала только постановку в очередь.
- В `reduce-scan` функция `bandwidth` считала `n*n` в `int` и переполнялась.
- В заданиях 1–3 данные копируются через `clEnqueueWriteBuffer` и `clEnqueueReadBuffer` вместо `cl::copy`.
  Старый способ включается переменной `OPENCL_COPY=map`, сравнение запускает `scripts/copy_experiment.sh`.
- Платформа с видеокартой выбирается автоматически, а переменные `OPENCL_PLATFORM` и `OPENCL_DEVICE`
  позволяют выбрать её вручную.
- Для Windows изменены Makefile, видеофайл пишется в бинарном режиме, трассировка лучей запускает
  ядро порциями по `RT_CHUNK` пикселей (по умолчанию 65536), чтобы драйвер не сбросил долгое ядро.
