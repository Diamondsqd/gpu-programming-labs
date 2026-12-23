# Результаты запуска

```
date: 2026-12-17T23:21:25+03:00
system: MINGW64_NT-10.0-26300 3.6.12-50c44b7c.x86_64 x86_64
compiler: g++.exe (Rev7, Built by MSYS2 project) 16.2.0
OPENCL_PLATFORM=NVIDIA OPENCL_DEVICE=

--- CPU / видеокарты (Windows) ---


Name                      : 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz
NumberOfCores             : 6
NumberOfLogicalProcessors : 12
MaxClockSpeed             : 2688





Name          : Intel(R) UHD Graphics
DriverVersion : 32.0.101.7088
AdapterRAM    : 2147479552

Name          : NVIDIA GeForce RTX 3050 Ti Laptop GPU
DriverVersion : 32.0.16.2101
AdapterRAM    : 4293918720




--- устройства OpenCL ---
Platform 0: NVIDIA CUDA | NVIDIA Corporation | OpenCL 3.0 CUDA 13.5.38
  Device 0: NVIDIA GeForce RTX 3050 Ti Laptop GPU
    type: GPU
    vendor: NVIDIA Corporation
    version: OpenCL 3.0 CUDA, driver: 621.01
    compute units: 20, clock: 1035 MHz
    global memory: 4095 MiB, local memory: 48 KiB
    max work-group size: 1024
Platform 1: Intel(R) OpenCL Graphics | Intel(R) Corporation | OpenCL 3.0 
  Device 0: Intel(R) UHD Graphics
    type: GPU
    vendor: Intel(R) Corporation
    version: OpenCL 3.0 NEO , driver: 32.0.101.7088
    compute units: 16, clock: 1450 MHz
    global memory: 7110 MiB, local memory: 64 KiB
    max work-group size: 512
```

## super-boring-task (последний запуск)
```
### запуск 3
Platform name: NVIDIA CUDA
Device name: NVIDIA GeForce RTX 3050 Ti Laptop GPU
           function              OpenMP        OpenCL total      OpenCL copy-in       OpenCL kernel     OpenCL copy-out    OpenMP bandwidth    OpenCL bandwidth
vector-times-vector              6059us             49006us             35379us               173us             13453us         62.3019GB/s         2182.01GB/s
matrix-times-vector             12029us             54984us             52505us              2416us                62us         104.625GB/s         520.918GB/s
matrix-times-matrix            297883us              5542us              1720us              3266us               555us        0.126723GB/s         11.5581GB/s
```

## reduce-scan (последний запуск)
```
### запуск 3
Platform name: NVIDIA CUDA
Device name: NVIDIA GeForce RTX 3050 Ti Laptop GPU
           function              OpenMP        OpenCL total      OpenCL copy-in       OpenCL kernel     OpenCL copy-out    OpenMP bandwidth    OpenCL bandwidth
             reduce              1843us              6261us              5527us               696us                37us          22.758GB/s          60.263GB/s
     scan-inclusive             10522us             13041us              5580us              2878us              4583us         7.97245GB/s         29.1474GB/s
```

## filter (последний запуск)
```
### запуск 3
Platform name: NVIDIA CUDA
Device name: NVIDIA GeForce RTX 3050 Ti Laptop GPU
           function              OpenMP        OpenCL total      OpenCL copy-in       OpenCL kernel     OpenCL copy-out
             filter              4285us              2432us               909us               857us               665us
```

## ray-tracing-benchmark
| size | OpenMP, мс | OpenCL, мс | Ускорение |
|---|---|---|---|
| 150x100 | 19.85 | 2.47 | 8.1x |
| 300x200 | 82.69 | 4.39 | 18.8x |
| 600x400 | 350.50 | 9.68 | 36.2x |
| 900x600 | 886.18 | 17.62 | 50.3x |
| 1200x800 | 1564.99 | 29.91 | 52.3x |

![ray-tracing-benchmark](ray-tracing-benchmark.png)

## sph-benchmark
| particles | OpenMP, мс | OpenCL, мс | Ускорение |
|---|---|---|---|
| 340 | 0.40 | 0.30 | 1.3x |
| 1000 | 0.80 | 0.41 | 2.0x |
| 2000 | 1.52 | 0.58 | 2.6x |
| 4000 | 5.10 | 1.01 | 5.0x |
| 8000 | 21.34 | 2.03 | 10.5x |
| 16000 | 99.12 | 5.49 | 18.1x |

![sph-benchmark](sph-benchmark.png)

![ray-tracing cpu](ray-tracing-cpu.png)
![ray-tracing gpu](ray-tracing-gpu.png)
