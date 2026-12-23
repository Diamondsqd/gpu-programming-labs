# Linux и Windows (MSYS2, см. docs/WINDOWS.md)
UNAME := $(shell uname -s 2>/dev/null)
ifneq (,$(or $(filter Windows_NT,$(OS)),$(findstring MINGW,$(UNAME)),$(findstring MSYS,$(UNAME))))
WINDOWS := 1
EXE := .exe
endif

build/ray-tracing$(EXE): main.cc theora.cc vector.hh ray.hh color.hh scene.hh theora.hh
	@mkdir -p build
	g++ -O3 -march=native -fopenmp $(shell pkg-config --cflags theoraenc) main.cc theora.cc -lOpenCL $(shell pkg-config --libs theoraenc) -o build/ray-tracing$(EXE)

clean:
	rm -rf build

.PHONY: clean
