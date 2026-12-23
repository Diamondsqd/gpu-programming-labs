# Linux и Windows (MSYS2, см. docs/WINDOWS.md)
UNAME := $(shell uname -s 2>/dev/null)
ifneq (,$(or $(filter Windows_NT,$(OS)),$(findstring MINGW,$(UNAME)),$(findstring MSYS,$(UNAME))))
WINDOWS := 1
EXE := .exe
endif

build/reduce-scan$(EXE): main.cc linear-algebra.hh reduce-scan.hh
	@mkdir -p build
	g++ -O3 -march=native -fopenmp main.cc -lOpenCL -o build/reduce-scan$(EXE)

clean:
	rm -rf build

.PHONY: clean
