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
LIBRARIES = ["pandas", "polars", "dask"]
OPERATIONS = ["filter", "groupby", "sort"]

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"
TMP_DIR = BASE_DIR / "output_tmp"

PARQUET_PATH = DATA_DIR / "data_1jt.parquet"
RAW_RESULTS = RESULTS_DIR / "hasil_compute.csv"
SUMMARY_RESULTS = RESULTS_DIR / "ringkasan_compute.csv"

LABELS = {
    "filter": "Filter",
    "groupby": "GroupBy + Agregasi",
    "sort": "Sort",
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


def load_source(library):
    if library == "pandas":
        return pd.read_parquet(PARQUET_PATH)
    if library == "polars":
        return pl.read_parquet(PARQUET_PATH)
    n_parts = max(1, os.cpu_count() or 4)
    return dd.read_parquet(str(PARQUET_PATH)).repartition(npartitions=n_parts).persist()


def make_compute_task(operation, library, frame):
    if operation == "filter":
        if library == "pandas":
            return lambda: frame[(frame["nilai"] > 100.0) & (frame["flag"])]
        if library == "polars":
            return lambda: frame.filter((pl.col("nilai") > 100.0) & pl.col("flag"))
        return lambda: frame[(frame["nilai"] > 100.0) & (frame["flag"])].compute()

    if operation == "groupby":
        if library == "pandas":
            return lambda: frame.groupby(
                ["kategori", "sub_kategori"], observed=True
            ).agg(
                rata_nilai=("nilai", "mean"),
                total_jumlah=("jumlah", "sum"),
                n_baris=("id", "count"),
            )
        if library == "polars":
            return lambda: frame.group_by(["kategori", "sub_kategori"]).agg(
                pl.col("nilai").mean().alias("rata_nilai"),
                pl.col("jumlah").sum().alias("total_jumlah"),
                pl.col("id").count().alias("n_baris"),
            )
        return lambda: (
            frame.groupby(["kategori", "sub_kategori"], observed=True)
            .agg({"nilai": "mean", "jumlah": "sum", "id": "count"})
            .compute()
        )

    if library == "pandas":
        return lambda: frame.sort_values(
            by=["nilai", "jumlah"], ascending=[False, True]
        )
    if library == "polars":
        return lambda: frame.sort(by=["nilai", "jumlah"], descending=[True, False])
    return lambda: frame.sort_values(
        by=["nilai", "jumlah"], ascending=[False, True]
    ).compute()


def measure(task):
    gc.collect()
    with PeakMemoryMonitor() as monitor:
        start = time.perf_counter()
        result = task()
        elapsed = time.perf_counter() - start
    n_rows = len(result)
    return elapsed, monitor.delta_mb, result, n_rows


def run_worker(operation, library, runs, warmup, output_json):
    dask.config.set(scheduler="threads")
    frame = load_source(library)
    task = make_compute_task(operation, library, frame)

    for _ in range(warmup):
        output = task()
        del output
        gc.collect()

    rows = []
    for run in range(1, runs + 1):
        elapsed, peak_mb, output, n_rows = measure(task)
        rows.append(
            {
                "library": library,
                "op": operation,
                "run": run,
                "seconds": round(elapsed, 4),
                "peak_mem_mb": round(peak_mb, 1),
                "result_rows": n_rows,
            }
        )
        del output
        gc.collect()

    del frame
    gc.collect()
    Path(output_json).write_text(json.dumps(rows), encoding="utf-8")


def run_benchmark():
    all_rows = []
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    for operation in OPERATIONS:
        for library in LIBRARIES:
            label = LABELS[operation]
            print(f"  {label:<20} {library:<8} ... ", end="", flush=True)

            worker_json = TMP_DIR / f"compute_worker_{operation}_{library}.json"
            if worker_json.exists():
                worker_json.unlink()

            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--op",
                operation,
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


def validate_results(raw):
    print("-" * 60)
    print("Validasi kesetaraan result_rows antar library:")
    all_ok = True
    for operation in OPERATIONS:
        subset = raw[raw["op"] == operation]
        counts = subset.groupby("library")["result_rows"].unique().to_dict()
        label = LABELS[operation]
        flat_vals = {
            lib: int(vals[0]) for lib, vals in counts.items() if len(vals) == 1
        }
        if len(flat_vals) == len(LIBRARIES) and len(set(flat_vals.values())) == 1:
            n_rows = next(iter(flat_vals.values()))
            print(f"  [OK] {label:<20} {n_rows:,} baris (pandas=polars=dask)")
        else:
            all_ok = False
            detail = ", ".join(
                f"{lib}={vals.tolist()}" for lib, vals in sorted(counts.items())
            )
            print(f"  [BEDA] {label:<18} {detail}")
    return all_ok


def summarize(raw):
    agg = (
        raw.groupby(["op", "library"])
        .agg(
            median_s=("seconds", "median"),
            std_s=("seconds", lambda s: s.std(ddof=1)),
            min_s=("seconds", "min"),
            max_s=("seconds", "max"),
            peak_mem_mb=("peak_mem_mb", "median"),
            result_rows=("result_rows", "median"),
        )
        .reset_index()
    )
    medians = agg.pivot_table(index="op", columns="library", values="median_s")
    agg["speedup_vs_pandas"] = [
        medians.loc[o, "pandas"] / m for o, m in zip(agg["op"], agg["median_s"])
    ]
    agg["skenario"] = [LABELS[o] for o in agg["op"]]
    return agg.sort_values(["op", "library"]).reset_index(drop=True)


def plot_waktu(summary):
    order = [LABELS[op] for op in OPERATIONS]
    colors = {"pandas": "#4C72B0", "polars": "#DD8452", "dask": "#55A868"}
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(order))
    width = 0.25

    for i, library in enumerate(LIBRARIES):
        values = [
            float(
                summary[(summary["skenario"] == s) & (summary["library"] == library)][
                    "median_s"
                ].iloc[0]
            )
            for s in order
        ]
        positions = [p + (i - 1) * width for p in x]
        bars = ax.bar(positions, values, width, label=library, color=colors[library])
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)

    ax.set_xticks(list(x))
    ax.set_xticklabels(order)
    ax.set_ylabel("Waktu median (detik)")
    ax.set_title("Waktu Eksekusi Median Operasi Komputasi (1 juta baris, 5 pengulangan)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(ax.get_ylim()[1] * 1.15, 0.1))
    ax.legend(title="Library")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "compute_waktu_median.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_speedup(summary):
    order = [LABELS[op] for op in OPERATIONS]
    colors = {"polars": "#DD8452", "dask": "#55A868"}
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.35

    for i, library in enumerate(["polars", "dask"]):
        values = [
            float(
                summary[(summary["skenario"] == s) & (summary["library"] == library)][
                    "speedup_vs_pandas"
                ].iloc[0]
            )
            for s in order
        ]
        positions = [p + (i - 0.5) * width for p in range(len(order))]
        bars = ax.bar(positions, values, width, label=library, color=colors[library])
        ax.bar_label(bars, fmt="%.2fx", fontsize=9, padding=2)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="pandas = 1x")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("Speedup terhadap pandas")
    ax.set_title("Kecepatan Relatif Operasi Komputasi terhadap pandas")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Library")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "compute_speedup.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_boxplot(raw):
    order = [LABELS[op] for op in OPERATIONS]
    plot_df = raw.copy()
    plot_df["skenario"] = [LABELS[o] for o in plot_df["op"]]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(
        data=plot_df,
        x="skenario",
        y="seconds",
        hue="library",
        order=order,
        hue_order=LIBRARIES,
        ax=ax,
    )
    ax.set_ylabel("Waktu eksekusi (detik)")
    ax.set_xlabel("")
    ax.set_title("Sebaran Waktu 5 Pengulangan Operasi Komputasi")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "compute_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    global N_RUNS, N_WARMUP
    parser = argparse.ArgumentParser(
        description="Benchmark operasi komputasi pandas, polars, dask."
    )
    parser.add_argument("--runs", type=int, default=N_RUNS)
    parser.add_argument("--warmup", type=int, default=N_WARMUP)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--op", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--library", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--output-json", type=str, help=argparse.SUPPRESS)
    args = parser.parse_args()

    N_RUNS = args.runs
    N_WARMUP = args.warmup

    if args.worker:
        run_worker(args.op, args.library, N_RUNS, N_WARMUP, args.output_json)
        return 0

    if not PARQUET_PATH.exists():
        print("Dataset belum ada. Jalankan generate_data.py terlebih dahulu.")
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    parquet_mb = PARQUET_PATH.stat().st_size / 1e6
    print(f"Dataset sumber : Parquet {parquet_mb:,.1f} MB (dimuat ke RAM sebelum timer)")
    print(f"Operasi        : {', '.join(LABELS[op] for op in OPERATIONS)}")
    print(
        f"Metode         : subprocess terisolasi per skenario | "
        f"{N_WARMUP} warm-up + {N_RUNS} pengulangan terukur"
    )
    print("-" * 60)

    raw = run_benchmark()
    summary = summarize(raw)

    raw.to_csv(RAW_RESULTS, index=False)
    summary.to_csv(SUMMARY_RESULTS, index=False)

    plot_waktu(summary)
    plot_speedup(summary)
    plot_boxplot(raw)

    all_ok = validate_results(raw)

    shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("-" * 60)
    tampilan = summary[
        ["skenario", "library", "median_s", "std_s", "peak_mem_mb", "speedup_vs_pandas"]
    ].copy()
    tampilan["median_s"] = tampilan["median_s"].map("{:.3f}".format)
    tampilan["std_s"] = tampilan["std_s"].map("{:.3f}".format)
    tampilan["speedup_vs_pandas"] = tampilan["speedup_vs_pandas"].map("{:.2f}x".format)
    print(tampilan.to_string(index=False))
    print("-" * 60)
    print(f"Hasil mentah : {RAW_RESULTS}")
    print(f"Ringkasan    : {SUMMARY_RESULTS}")
    print(f"Grafik       : {PLOTS_DIR}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
