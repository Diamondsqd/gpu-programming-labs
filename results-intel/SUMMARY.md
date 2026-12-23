# Результаты запуска

```
date: 2026-12-17T22:37:39+03:00
system: MINGW64_NT-10.0-26300 3.6.12-50c44b7c.x86_64 x86_64
compiler: g++.exe (Rev7, Built by MSYS2 project) 16.2.0
OPENCL_PLATFORM=Intel OPENCL_DEVICE=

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
Platform name: Intel(R) OpenCL Graphics
Device name: Intel(R) UHD Graphics
           function              OpenMP        OpenCL total      OpenCL copy-in       OpenCL kernel     OpenCL copy-out    OpenMP bandwidth    OpenCL bandwidth
vector-times-vector              7527us             31372us             17315us               279us             13777us         50.1511GB/s            1353GB/s
matrix-times-vector             16544us            133631us            101169us             32417us                44us         76.0721GB/s         38.8234GB/s
matrix-times-matrix            436811us             70395us              2328us             67318us               748us       0.0864189GB/s        0.560752GB/s
```

## reduce-scan (последний запуск)
```
### запуск 3
Platform name: Intel(R) OpenCL Graphics
Device name: Intel(R) UHD Graphics
           function              OpenMP        OpenCL total      OpenCL copy-in       OpenCL kernel     OpenCL copy-out    OpenMP bandwidth    OpenCL bandwidth
             reduce              2375us             12512us              7971us              4519us                21us         17.6602GB/s         9.28149GB/s
     scan-inclusive             13342us             25713us              5334us             16887us              3491us         6.28737GB/s         4.96749GB/s
```

## filter (последний запуск)
```
### запуск 3
Platform name: Intel(R) OpenCL Graphics
Device name: Intel(R) UHD Graphics
           function              OpenMP        OpenCL total      OpenCL copy-in       OpenCL kernel     OpenCL copy-out
             filter              5234us              5569us              1262us              3740us               565us
```

## ray-tracing-benchmark
| size | OpenMP, мс | OpenCL, мс | Ускорение |
|---|---|---|---|
| 150x100 | 24.22 | 13.22 | 1.8x |
| 300x200 | 101.40 | 35.65 | 2.8x |
| 600x400 | 458.01 | 142.02 | 3.2x |
| 900x600 | 1062.44 | 318.75 | 3.3x |
| 1200x800 | 1842.97 | 570.61 | 3.2x |

![ray-tracing-benchmark](ray-tracing-benchmark.png)

## sph-benchmark
| particles | OpenMP, мс | OpenCL, мс | Ускорение |
|---|---|---|---|
| 340 | 0.47 | 0.71 | 0.7x |
| 1000 | 0.94 | 1.85 | 0.5x |
| 2000 | 1.92 | 3.97 | 0.5x |
| 4000 | 7.44 | 8.50 | 0.9x |
| 8000 | 24.33 | 20.90 | 1.2x |
| 16000 | 110.58 | 71.01 | 1.6x |

![sph-benchmark](sph-benchmark.png)

![ray-tracing cpu](ray-tracing-cpu.png)
![ray-tracing gpu](ray-tracing-gpu.png)
