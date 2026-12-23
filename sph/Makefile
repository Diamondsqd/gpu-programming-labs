# Linux и Windows (MSYS2, см. docs/WINDOWS.md)
UNAME := $(shell uname -s 2>/dev/null)
ifneq (,$(or $(filter Windows_NT,$(OS)),$(findstring MINGW,$(UNAME)),$(findstring MSYS,$(UNAME))))
WINDOWS := 1
EXE := .exe
endif

ifdef WINDOWS
# в MinGW нет pkg-config для GL
GL_CFLAGS :=
GL_LIBS := -lglew32 -lfreeglut -lglu32 -lopengl32
else
GL_CFLAGS := $(shell pkg-config --cflags glut glu gl glew)
GL_LIBS := $(shell pkg-config --libs glut glu gl glew)
endif

build/sph$(EXE): main.cc theora.cc opengl.hh theora.hh vector.hh
	@mkdir -p build
	g++ -O3 -march=native -fopenmp $(shell pkg-config --cflags theoraenc) $(GL_CFLAGS) main.cc theora.cc -lOpenCL $(shell pkg-config --libs theoraenc) $(GL_LIBS) -o build/sph$(EXE)

ifdef WINDOWS
run: build/sph$(EXE)
	./build/sph$(EXE)
else
run: build/sph$(EXE)
	Xvfb :123 -screen 0 800x600x24 &
	env DISPLAY=:123 ./build/sph

vglrun: build/sph$(EXE)
	env LD_LIBRARY_PATH=$(LIBRARY_PATH) vglrun ./build/sph
endif

clean:
	rm -rf build

.PHONY: run vglrun clean
