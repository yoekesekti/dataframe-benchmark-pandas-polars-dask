import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import dask
import dask.dataframe as dd
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import psutil
import seaborn as sns

warnings.filterwarnings("ignore")

N_RUNS = 5
N_WARMUP = 1
LIBRARIES_READ = ["pandas", "polars", "dask"]
LIBRARIES_WRITE = ["pandas", "polars", "dask", "dask_multipart"]
ALL_LIBRARIES = ["pandas", "polars", "dask", "dask_multipart"]
OPERATIONS = ["read", "write"]
FORMATS = ["csv", "parquet"]
DASK_BLOCKSIZE = "16MB"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"
TMP_DIR = BASE_DIR / "output_tmp"

CSV_PATH = DATA_DIR / "data_1jt.csv"
PARQUET_PATH = DATA_DIR / "data_1jt.parquet"
RAW_RESULTS = RESULTS_DIR / "hasil_benchmark.csv"
SUMMARY_RESULTS = RESULTS_DIR / "ringkasan.csv"

LABELS = {
    ("read", "csv"): "Baca CSV",
    ("write", "csv"): "Tulis CSV",
    ("read", "parquet"): "Baca Parquet",
    ("write", "parquet"): "Tulis Parquet",
}

LIB_COLORS = {
    "pandas": "#4C72B0",
    "polars": "#DD8452",
    "dask": "#55A868",
    "dask_multipart": "#8172B3",
}


class PeakMemoryMonitor:
    def __init__(self, interval=0.002):
        self.interval = interval
        self.baseline = 0
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self):
        return psutil.Process().memory_info().rss

    def _loop(self):
        while not self._stop.is_set():
            rss = self._sample()
            if rss > self.peak:
                self.peak = rss
            self._stop.wait(self.interval)

    def __enter__(self):
        self.baseline = self._sample()
        self.peak = self.baseline
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        rss = self._sample()
        if rss > self.peak:
            self.peak = rss
        self._stop.set()
        self._thread.join()

    @property
    def delta_mb(self):
        return max(0.0, (self.peak - self.baseline) / 1e6)


def load_source(library, format_="parquet"):
    if format_ == "parquet":
        if library == "pandas":
            return pd.read_parquet(PARQUET_PATH)
        if library == "polars":
            return pl.read_parquet(PARQUET_PATH)
        if library == "dask_multipart":
            n_parts = max(1, os.cpu_count() or 4)
            return (
                dd.read_parquet(str(PARQUET_PATH))
                .repartition(npartitions=n_parts)
                .persist()
            )
        return dd.read_parquet(str(PARQUET_PATH)).repartition(npartitions=1).persist()

    if library == "pandas":
        return pd.read_csv(CSV_PATH)
    if library == "polars":
        return pl.read_csv(CSV_PATH)
    if library == "dask_multipart":
        n_parts = max(1, os.cpu_count() or 4)
        return (
            dd.read_csv(str(CSV_PATH), blocksize=DASK_BLOCKSIZE)
            .repartition(npartitions=n_parts)
            .persist()
        )
    return (
        dd.read_csv(str(CSV_PATH), blocksize=DASK_BLOCKSIZE)
        .repartition(npartitions=1)
        .persist()
    )


def make_read_task(format_, library):
    if format_ == "csv":
        if library == "pandas":
            return lambda: pd.read_csv(CSV_PATH)
        if library == "polars":
            return lambda: pl.read_csv(CSV_PATH)
        return lambda: dd.read_csv(str(CSV_PATH), blocksize=DASK_BLOCKSIZE).compute()
    if library == "pandas":
        return lambda: pd.read_parquet(PARQUET_PATH)
    if library == "polars":
        return lambda: pl.read_parquet(PARQUET_PATH)
    return lambda: dd.read_parquet(str(PARQUET_PATH)).compute()


def clean_target(path):
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def make_write_task(format_, library):
    frame = load_source(library, "parquet")
    if library == "dask_multipart":
        target = TMP_DIR / f"keluaran_dask_multipart_{format_}"
    else:
        target = TMP_DIR / f"keluaran_{library}.{format_}"

    is_dir_target = library == "dask_multipart"

    if format_ == "csv":
        if library == "pandas":
            def task():
                frame.to_csv(target, index=False)
                return target
        elif library == "polars":
            def task():
                frame.write_csv(target)
                return target
        elif library == "dask":
            def task():
                frame.to_csv(str(target), index=False, single_file=True)
                return target
        else:
            def task():
                frame.to_csv(str(target / "part-*.csv"), index=False)
                return target
    else:
        if library == "pandas":
            def task():
                frame.to_parquet(target, index=False, compression="snappy")
                return target
        elif library == "polars":
            def task():
                frame.write_parquet(target, compression="snappy")
                return target
        else:
            def task():
                frame.to_parquet(
                    str(target),
                    write_index=False,
                    compression="snappy",
                    overwrite=True,
                )
                return target
    return task, target, is_dir_target


def path_size(path):
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prepare_target(target, is_dir_target):
    clean_target(target)
    if is_dir_target:
        target.mkdir(parents=True, exist_ok=True)


def measure(task, is_write, target=None, is_dir_target=False):
    if is_write and target is not None:
        prepare_target(target, is_dir_target)
    gc.collect()
    with PeakMemoryMonitor() as monitor:
        start = time.perf_counter()
        result = task()
        elapsed = time.perf_counter() - start
    size = path_size(result) if is_write else None
    return elapsed, monitor.delta_mb, result, size


def run_worker(operation, format_, library, runs, warmup, output_json):
    dask.config.set(scheduler="threads")
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    source_size = (CSV_PATH if format_ == "csv" else PARQUET_PATH).stat().st_size
    is_write = operation == "write"
    if is_write:
        task, target, is_dir_target = make_write_task(format_, library)
    else:
        task, target, is_dir_target = make_read_task(format_, library), None, False

    for _ in range(warmup):
        if is_write and target is not None:
            prepare_target(target, is_dir_target)
        output = task()
        if not is_write:
            del output
        gc.collect()

    rows = []
    for run in range(1, runs + 1):
        elapsed, peak_mb, output, written = measure(
            task, is_write, target, is_dir_target
        )
        file_bytes = written if is_write else source_size
        rows.append(
            {
                "library": library,
                "format": format_,
                "op": operation,
                "run": run,
                "seconds": round(elapsed, 4),
                "throughput_mbps": round(file_bytes / 1e6 / elapsed, 1),
                "peak_mem_mb": round(peak_mb, 1),
                "file_bytes": file_bytes,
            }
        )
        if not is_write:
            del output
        gc.collect()

    if is_write and target is not None:
        clean_target(target)

    Path(output_json).write_text(json.dumps(rows), encoding="utf-8")


def run_benchmark():
    all_rows = []
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    for operation in OPERATIONS:
        libs = LIBRARIES_WRITE if operation == "write" else LIBRARIES_READ
        for format_ in FORMATS:
            for library in libs:
                label = LABELS[(operation, format_)]
                print(f"  {label:<14} {library:<16} ... ", end="", flush=True)

                worker_json = TMP_DIR / f"worker_{operation}_{format_}_{library}.json"
                if worker_json.exists():
                    worker_json.unlink()

                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--op",
                    operation,
                    "--format",
                    format_,
                    "--library",
                    library,
                    "--runs",
                    str(N_RUNS),
                    "--warmup",
                    str(N_WARMUP),
                    "--output-json",
                    str(worker_json),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    print("GAGAL")
                    if proc.stderr:
                        print(proc.stderr.strip())
                    raise RuntimeError(
                        f"Worker gagal untuk {label} / {library} (exit {proc.returncode})"
                    )

                rows = json.loads(worker_json.read_text(encoding="utf-8"))
                worker_json.unlink(missing_ok=True)
                all_rows.extend(rows)

                median_s = pd.Series([r["seconds"] for r in rows]).median()
                print(f"median {median_s:.3f} dtk")

    return pd.DataFrame(all_rows)


def summarize(raw):
    agg = (
        raw.groupby(["format", "op", "library"])
        .agg(
            median_s=("seconds", "median"),
            std_s=("seconds", lambda s: s.std(ddof=1)),
            min_s=("seconds", "min"),
            max_s=("seconds", "max"),
            throughput_mbps=("throughput_mbps", "median"),
            peak_mem_mb=("peak_mem_mb", "median"),
        )
        .reset_index()
    )
    medians = agg.pivot_table(
        index=["format", "op"], columns="library", values="median_s"
    )
    agg["speedup_vs_pandas"] = [
        medians.loc[(f, o), "pandas"] / m
        for f, o, m in zip(agg["format"], agg["op"], agg["median_s"])
    ]
    agg["skenario"] = [LABELS[(o, f)] for f, o in zip(agg["format"], agg["op"])]
    return agg.sort_values(["format", "op", "library"]).reset_index(drop=True)


def _plot_metric_by_format(summary, metric, ylabel, title, filename, fmt):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, format_ in zip(axes, FORMATS):
        subset = summary[summary["format"] == format_]
        ops = ["read", "write"]
        width = 0.2
        x = range(len(ops))
        for i, library in enumerate(ALL_LIBRARIES):
            values = []
            positions = []
            for p, op in zip(x, ops):
                match = subset[(subset["op"] == op) & (subset["library"] == library)]
                if not match.empty:
                    values.append(float(match[metric].iloc[0]))
                    positions.append(p + (i - 1.5) * width)
            if not values:
                continue
            bars = ax.bar(
                positions, values, width, label=library, color=LIB_COLORS[library]
            )
            ax.bar_label(bars, fmt=fmt, fontsize=8, padding=2)
        ax.set_xticks(list(x))
        ax.set_xticklabels(["Baca", "Tulis"])
        ax.set_title(f"Format {format_.upper()}")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.15, 0.1 if metric == "median_s" else 10))
    axes[0].legend(title="Library")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_waktu(summary):
    _plot_metric_by_format(
        summary,
        metric="median_s",
        ylabel="Waktu median (detik)",
        title="Waktu Eksekusi Median per Skenario (1 juta baris, 5 pengulangan)",
        filename="waktu_median.png",
        fmt="%.3f",
    )


def plot_throughput(summary):
    _plot_metric_by_format(
        summary,
        metric="throughput_mbps",
        ylabel="Throughput (MB/detik)",
        title="Throughput I/O per Skenario",
        filename="throughput.png",
        fmt="%.1f",
    )


def plot_speedup(summary):
    order = ["Baca CSV", "Tulis CSV", "Baca Parquet", "Tulis Parquet"]
    fig, ax = plt.subplots(figsize=(12, 5))
    width = 0.25
    compare_libs = ["polars", "dask", "dask_multipart"]

    for i, library in enumerate(compare_libs):
        values = []
        positions = []
        for p, s in enumerate(order):
            match = summary[(summary["skenario"] == s) & (summary["library"] == library)]
            if not match.empty:
                values.append(float(match["speedup_vs_pandas"].iloc[0]))
                positions.append(p + (i - 1) * width)
        if not values:
            continue
        bars = ax.bar(
            positions, values, width, label=library, color=LIB_COLORS[library]
        )
        ax.bar_label(bars, fmt="%.2fx", fontsize=8, padding=2)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="pandas = 1x")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("Speedup terhadap pandas")
    ax.set_title("Kecepatan Relatif terhadap pandas (lebih tinggi = lebih cepat)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Library")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "speedup.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_boxplot(raw):
    order = ["Baca CSV", "Tulis CSV", "Baca Parquet", "Tulis Parquet"]
    plot_df = raw.copy()
    plot_df["skenario"] = [LABELS[(o, f)] for f, o in zip(plot_df["format"], plot_df["op"])]
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(
        data=plot_df,
        x="skenario",
        y="seconds",
        hue="library",
        order=order,
        hue_order=ALL_LIBRARIES,
        ax=ax,
    )
    ax.set_ylabel("Waktu eksekusi (detik)")
    ax.set_xlabel("")
    ax.set_title("Sebaran Waktu 5 Pengulangan per Skenario")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "boxplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    global N_RUNS, N_WARMUP
    parser = argparse.ArgumentParser(
        description="Benchmark I/O pandas, polars, dask (single & multipart)."
    )
    parser.add_argument("--runs", type=int, default=N_RUNS)
    parser.add_argument("--warmup", type=int, default=N_WARMUP)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--op", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--format", type=str, dest="format_", help=argparse.SUPPRESS)
    parser.add_argument("--library", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--output-json", type=str, help=argparse.SUPPRESS)
    args = parser.parse_args()

    N_RUNS = args.runs
    N_WARMUP = args.warmup

    if args.worker:
        run_worker(
            args.op, args.format_, args.library, N_RUNS, N_WARMUP, args.output_json
        )
        return 0

    if not CSV_PATH.exists() or not PARQUET_PATH.exists():
        print("Dataset belum ada. Jalankan generate_data.py terlebih dahulu.")
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_mb = CSV_PATH.stat().st_size / 1e6
    parquet_mb = PARQUET_PATH.stat().st_size / 1e6
    print(f"Dataset: CSV {csv_mb:,.1f} MB | Parquet {parquet_mb:,.1f} MB")
    print(
        f"Metode : subprocess terisolasi per skenario | "
        f"{N_WARMUP} warm-up + {N_RUNS} pengulangan terukur"
    )
    print("-" * 60)

    raw = run_benchmark()
    summary = summarize(raw)

    raw.to_csv(RAW_RESULTS, index=False)
    summary.to_csv(SUMMARY_RESULTS, index=False)

    plot_waktu(summary)
    plot_throughput(summary)
    plot_speedup(summary)
    plot_boxplot(raw)

    shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("-" * 60)
    tampilan = summary[
        [
            "skenario",
            "library",
            "median_s",
            "std_s",
            "throughput_mbps",
            "peak_mem_mb",
            "speedup_vs_pandas",
        ]
    ].copy()
    tampilan["median_s"] = tampilan["median_s"].map("{:.3f}".format)
    tampilan["std_s"] = tampilan["std_s"].map("{:.3f}".format)
    tampilan["speedup_vs_pandas"] = tampilan["speedup_vs_pandas"].map("{:.2f}x".format)
    print(tampilan.to_string(index=False))
    print("-" * 60)
    print(f"Hasil mentah : {RAW_RESULTS}")
    print(f"Ringkasan    : {SUMMARY_RESULTS}")
    print(f"Grafik       : {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
