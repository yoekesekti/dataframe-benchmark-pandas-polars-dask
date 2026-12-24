import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 1_000_000
SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "data_1jt.csv"
PARQUET_PATH = DATA_DIR / "data_1jt.parquet"

KATEGORI = np.array([f"KATEGORI_{i:02d}" for i in range(10)])
SUB_KATEGORI = np.array([f"SUB_{i:03d}" for i in range(50)])
KATA = np.array(
    [
        "analisis",
        "data",
        "sistem",
        "bertingkat",
        "informasi",
        "proses",
        "nilai",
        "hasil",
        "uji",
        "waktu",
        "memori",
        "berkas",
        "baris",
        "kolom",
        "metode",
        "evaluasi",
        "bandingkan",
        "performa",
    ]
)


def generate_dataframe(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tanggal = pd.to_datetime("2020-01-01") + pd.to_timedelta(
        rng.integers(0, 1826, n_rows), unit="D"
    )

    kata_acak = [pd.Series(rng.choice(KATA, n_rows), dtype="string") for _ in range(4)]
    deskripsi = kata_acak[0]
    for bagian in kata_acak[1:]:
        deskripsi = deskripsi.str.cat(bagian, sep=" ")

    return pd.DataFrame(
        {
            "id": rng.integers(1, 2_000_000_000, n_rows, dtype=np.int32),
            "tanggal": tanggal,
            "kategori": rng.choice(KATEGORI, n_rows),
            "sub_kategori": rng.choice(SUB_KATEGORI, n_rows),
            "nilai": np.round(rng.normal(100.0, 25.0, n_rows), 4),
            "jumlah": rng.integers(0, 1_000_000, n_rows, dtype=np.int64),
            "flag": rng.random(n_rows) < 0.3,
            "deskripsi": deskripsi.astype(object),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate dataset benchmark.")
    parser.add_argument("--force", action="store_true", help="regenerate walaupun sudah ada")
    parser.add_argument("--rows", type=int, default=N_ROWS)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CSV_PATH.exists() and PARQUET_PATH.exists() and not args.force:
        print(f"Dataset sudah ada, dilewati: {CSV_PATH.name}, {PARQUET_PATH.name}")
        return 0

    print(f"Membuat {args.rows:,} baris data sintetis ...")
    df = generate_dataframe(args.rows)

    df.to_csv(CSV_PATH, index=False)
    df.to_parquet(PARQUET_PATH, index=False, compression="snappy")

    csv_mb = CSV_PATH.stat().st_size / 1e6
    parquet_mb = PARQUET_PATH.stat().st_size / 1e6

    print(f"Selesai. Shape: {df.shape}")
    print(f"CSV     : {CSV_PATH} ({csv_mb:,.1f} MB)")
    print(f"Parquet : {PARQUET_PATH} ({parquet_mb:,.1f} MB)")
    print("\nTipe data:")
    print(df.dtypes.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
