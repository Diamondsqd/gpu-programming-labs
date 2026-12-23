# Сборка на Windows

Программы собираются в MSYS2 компилятором g++ из MinGW-w64: так сохраняются флаги `-O3 -march=native`
и работает OpenMP. Visual Studio не подходит (нет `-march=native`, OpenMP только версии 2.0). В WSL2
OpenCL на видеокарте обычно недоступен. Нужен установленный драйвер видеокарты, OpenCL входит в него.

## Установка

1. Установите MSYS2 с https://www.msys2.org (путь по умолчанию `C:\msys64`).
2. Откройте из меню «Пуск» терминал «MSYS2 UCRT64» (не «MSYS2 MSYS» и не «MINGW64») и обновите систему
   командой `pacman -Syu`. Если окно закроется, откройте его снова и повторите команду.
3. Установите пакеты (на вопрос о выборе пакетов группы нажмите Enter):

```
pacman -S --needed base-devel git make \
  mingw-w64-ucrt-x86_64-toolchain mingw-w64-ucrt-x86_64-pkgconf \
  mingw-w64-ucrt-x86_64-opencl-headers mingw-w64-ucrt-x86_64-opencl-clhpp mingw-w64-ucrt-x86_64-opencl-icd \
  mingw-w64-ucrt-x86_64-libtheora mingw-w64-ucrt-x86_64-libogg \
  mingw-w64-ucrt-x86_64-freeglut mingw-w64-ucrt-x86_64-glew \
  mingw-w64-ucrt-x86_64-python mingw-w64-ucrt-x86_64-python-matplotlib mingw-w64-ucrt-x86_64-python-pillow
```

Если для какого-то пакета pacman пишет `target not found`, его имя можно найти командой `pacman -Ss`.

## Проверка видеокарты

Проект нужно держать в папке без пробелов и русских букв, например `C:\labs\gpu-labs`. В терминале
этот путь записывается как `/c/labs/gpu-labs`.

```
cd /c/labs/gpu-labs
g++ tools/list-devices.cc -lOpenCL -o /tmp/list-devices && /tmp/list-devices
```

В списке должна быть видеокарта с `type: GPU`. Если выводится `No OpenCL platforms found`, драйвер
не установлен или устарел. На ноутбуке с двумя видеокартами будет две платформы, нужную выбирают
переменной `OPENCL_PLATFORM` (часть названия платформы из этого списка).

## Запуск

```
cd super-boring-task
make
./build/super-boring-task
```

Все задания сразу:

```
cd /c/labs/gpu-labs
OPENCL_PLATFORM=NVIDIA ./scripts/run_all.sh
```

Результаты записываются в `results/`. Для другой папки используется `RESULTS_DIR=results-nvidia`.
Программы запускаются только из терминала UCRT64, иначе `.exe` не найдёт библиотеки из `C:\msys64\ucrt64\bin`.
Перед замерами ноутбук лучше подключить к питанию.

## Возможные проблемы

| Сообщение | Причина |
|---|---|
| `cannot find -lOpenCL` | не установлен `opencl-icd` или открыт не терминал UCRT64 |
| `CL/cl2.hpp` или `CL/opencl.hpp: No such file` | не установлен `opencl-clhpp` |
| `theoraenc` или `glew` не найден | не установлен соответствующий пакет |
| `Unable to find OpenCL platforms` | не установлен драйвер видеокарты |
| `missing separator` в `make` | в Makefile окончания строк CRLF: `sed -i 's/\r$//' Makefile` |
| `\r: command not found` в `run_all.sh` | то же для скрипта: `sed -i 's/\r$//' scripts/run_all.sh` |
| экран мигнул, `CL_OUT_OF_RESOURCES` | драйвер сбросил слишком долгое ядро (TDR), для трассировки помогает меньший `RT_CHUNK`, например `RT_CHUNK=16384` |
