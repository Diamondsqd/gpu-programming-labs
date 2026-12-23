#!/usr/bin/env python3
"""Замеры OpenMP и OpenCL, таблица и график.

python3 benchmark.py rt  --binary ray-tracing/build/ray-tracing --sizes 150x100 300x200 600x400 --steps 5
python3 benchmark.py sph --binary sph/build/sph --particles 340 1000 4000 16000 --frames 60

Результат: <prefix>.csv, <prefix>.md, <prefix>.png.
"""
import argparse, os, re, statistics, subprocess, sys, time

# русский текст в консоли Windows
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def find_binary(path):
    if sys.platform in ("win32", "cygwin", "msys") and not os.path.exists(path) \
            and os.path.exists(path + ".exe"):
        return path + ".exe"
    return path

def run(cmd, env=None, timeout=None):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       encoding="utf-8", errors="replace", env=env, timeout=timeout)
    if p.returncode != 0:
        sys.exit("command failed: %s\n%s" % (" ".join(cmd), p.stdout))
    return p.stdout

def median_without_first(values, skip):
    vals = values[skip:] if len(values) > skip else values
    return statistics.median(vals)

def bench_rt(args):
    args.binary = find_binary(args.binary)
    rows = []
    for size in args.sizes:
        nx, ny = size.split("x")
        row = {"size": size, "pixels": int(nx) * int(ny)}
        for version in ("cpu", "gpu"):
            out = run([args.binary, version, nx, ny, str(args.steps)])
            times = [int(m.group(3)) for m in
                     re.finditer(r"^\s+(\d+)\s+(\d+)\s+(\d+)\s*$", out, re.M)]
            if not times:
                sys.exit("cannot parse output:\n" + out)
            # мкс в мс, первый шаг GPU пропускается как прогрев
            row[version + "_ms"] = median_without_first(times, 1 if version == "gpu" else 0) / 1000
            print(size, version, "%.2f ms" % row[version + "_ms"], flush=True)
        rows.append(row)
    return rows, "pixels", "Размер изображения (пикселей)", "Время кадра, мс"

def bench_sph(args):
    args.binary = find_binary(args.binary)
    env = dict(os.environ)
    xvfb = None
    # виртуальный дисплей нужен только на Linux без экрана
    if sys.platform.startswith("linux") and not env.get("DISPLAY"):
        xvfb = subprocess.Popen(["Xvfb", ":123", "-screen", "0", "800x600x24"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        env["DISPLAY"] = ":123"
        time.sleep(2)
    rows = []
    try:
        for n in args.particles:
            row = {"particles": n}
            for version in ("cpu", "gpu"):
                out = run([args.binary, version, str(n), str(args.frames)], env=env)
                times = [float(m.group(1)) for m in
                         re.finditer(r"^\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$", out, re.M)]
                if not times:
                    sys.exit("cannot parse output:\n" + out)
                # секунды в мс, первые кадры пропускаются
                row[version + "_ms"] = median_without_first(times, 3) * 1000
                print(n, version, "%.3f ms" % row[version + "_ms"], flush=True)
            rows.append(row)
    finally:
        if xvfb:
            xvfb.terminate()
    return rows, "particles", "Количество частиц", "Время кадра, мс"

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="task", required=True)
    rt = sub.add_parser("rt")
    rt.add_argument("--binary", required=True)
    rt.add_argument("--sizes", nargs="+", default=["150x100", "300x200", "600x400", "900x600", "1200x800"])
    rt.add_argument("--steps", type=int, default=5)
    rt.add_argument("--prefix", default="ray-tracing-benchmark")
    sph = sub.add_parser("sph")
    sph.add_argument("--binary", required=True)
    sph.add_argument("--particles", nargs="+", type=int, default=[340, 1000, 2000, 4000, 8000, 16000])
    sph.add_argument("--frames", type=int, default=60)
    sph.add_argument("--prefix", default="sph-benchmark")
    args = ap.parse_args()
    rows, xkey, xlabel, ylabel = (bench_rt if args.task == "rt" else bench_sph)(args)

    keys = list(rows[0].keys()) + ["speedup"]
    with open(args.prefix + ".csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            r["speedup"] = r["cpu_ms"] / r["gpu_ms"]
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(args.prefix + ".md", "w", encoding="utf-8") as f:
        first = list(rows[0].keys())[0]
        f.write("| %s | OpenMP, мс | OpenCL, мс | Ускорение |\n|---|---|---|---|\n" % first)
        for r in rows:
            f.write("| %s | %.2f | %.2f | %.1fx |\n" % (r[first], r["cpu_ms"], r["gpu_ms"], r["speedup"]))
    print(open(args.prefix + ".md", encoding="utf-8").read())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [r[xkey] for r in rows]
    plt.figure(figsize=(7, 4.5))
    plt.plot(xs, [r["cpu_ms"] for r in rows], "o-", label="OpenMP (CPU)")
    plt.plot(xs, [r["gpu_ms"] for r in rows], "s-", label="OpenCL (GPU)")
    plt.xlabel(xlabel); plt.ylabel(ylabel)
    plt.xscale("log"); plt.yscale("log")
    plt.grid(True, which="both", alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(args.prefix + ".png", dpi=150)
    print("saved %s.csv, %s.md, %s.png" % (args.prefix, args.prefix, args.prefix))

if __name__ == "__main__":
    main()
