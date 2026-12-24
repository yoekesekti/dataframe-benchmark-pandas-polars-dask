# Dataframe Benchmark: pandas vs polars vs dask

Perbandingan performa **pandas**, **polars**, dan **dask** pada dataset sintetis **1 juta baris × 8 kolom** (`data_1jt.csv` 93,0 MB vs `data_1jt.parquet` 28,9 MB):

- **Operasi I/O** (`benchmark_io.py`): baca dan tulis format **CSV** serta **Parquet** (14 kombinasi, termasuk varian `dask_multipart` 8 partisi untuk operasi tulis).
- **Operasi komputasi** (`benchmark_compute.py`): `Filter`, `GroupBy + Agregasi`, dan `Sort` (9 kombinasi, dilengkapi validasi kesetaraan `result_rows`).

## Ringkasan Hasil

### Operasi I/O (median 5 pengulangan, subprocess terisolasi)

| Skenario | Library / Varian | Waktu (dtk) | Throughput (MB/dtk) | Speedup vs pandas |
|---|---|---:|---:|---:|
| Baca CSV | `pandas` | 5,107 | 18,2 | 1,00× |
| Baca CSV | `polars` | **0,252** | **369,3** | **20,29×** |
| Baca CSV | `dask` | 4,744 | 19,6 | 1,08× |
| Tulis CSV | `pandas` | 15,957 | 5,8 | 1,00× |
| Tulis CSV | `polars` | **0,598** | **185,7** | **26,71×** |
| Tulis CSV | `dask` | 15,052 | 6,2 | 1,06× |
| Tulis CSV | `dask_multipart` | 14,598 | 6,4 | 1,09× |
| Baca Parquet | `pandas` | 1,234 | 23,4 | 1,00× |
| Baca Parquet | `polars` | **0,245** | **117,5** | **5,03×** |
| Baca Parquet | `dask` | 1,102 | 26,2 | 1,12× |
| Tulis Parquet | `pandas` | 1,637 | 17,6 | 1,00× |
| Tulis Parquet | `polars` | **0,263** | **98,7** | **6,23×** |
| Tulis Parquet | `dask` | 1,152 | 25,1 | 1,42× |
| Tulis Parquet | `dask_multipart` | 0,635 | 52,9 | 2,58× |

### Operasi Komputasi (median 5 pengulangan, subprocess terisolasi)

| Operasi | Library | Waktu (dtk) | Delta Memori (MB) | Speedup vs pandas |
|---|---|---:|---:|---:|
| `Filter` (150.159 baris) | `pandas` | 0,036 | 9,8 | 1,00× |
| `Filter` (150.159 baris) | `polars` | **0,004** | **1,3** | **8,73×** |
| `Filter` (150.159 baris) | `dask` | 2,182 | 9,1 | 0,02× |
| `GroupBy + Agregasi` (500 baris) | `pandas` | 0,420 | 40,3 | 1,00× |
| `GroupBy + Agregasi` (500 baris) | `polars` | **0,068** | **4,7** | **6,15×** |
| `GroupBy + Agregasi` (500 baris) | `dask` | 0,242 | 46,3 | 1,74× |
| `Sort` (1.000.000 baris) | `pandas` | 1,886 | 86,7 | 1,00× |
| `Sort` (1.000.000 baris) | `polars` | **0,185** | **0,2** | **10,19×** |
| `Sort` (1.000.000 baris) | `dask` | 3,005 | 117,4 | 0,63× |

## Visualisasi

![Speedup Operasi I/O](plots/speedup.png)
![Speedup Operasi Komputasi](plots/compute_speedup.png)

Grafik lengkap lainnya tersedia di folder [`plots/`](plots/), dan data mentah serta ringkasan CSV tersedia di folder [`results/`](results/).

## Struktur Repositori

- `generate_data.py` — membangkitkan dataset sintetis `data/data_1jt.csv` dan `data/data_1jt.parquet` (`seed = 42`).
- `benchmark_io.py` — menjalankan benchmark baca/tulis dalam subprocess terisolasi, menyimpan CSV hasil dan grafik I/O.
- `benchmark_compute.py` — menjalankan benchmark `Filter`, `GroupBy + Agregasi`, dan `Sort` dalam subprocess terisolasi, memvalidasi kesetaraan hasil, serta menyimpan CSV hasil dan grafik komputasi.
- `requirements.txt` — daftar dependensi Python.
- `results/` — hasil mentah dan ringkasan benchmark (`.csv`).
- `plots/` — grafik perbandingan performa (`.png`).

## Instalasi

```powershell
python -m pip install -r requirements.txt
```

## Cara Menjalankan

1. **Buat dataset** (dilewati otomatis jika sudah ada; gunakan `--force` untuk membuat ulang):
   ```powershell
   python generate_data.py
   ```
2. **Jalankan benchmark I/O**:
   ```powershell
   python benchmark_io.py
   ```
   Opsi tambahan: `--runs 5 --warmup 1`
3. **Jalankan benchmark komputasi**:
   ```powershell
   python benchmark_compute.py
   ```
   Opsi tambahan: `--runs 5 --warmup 1`

## Catatan Metodologi

- Pengujian dilakukan pada Windows 11, Intel Core i5-1035G7 (4 core / 8 thread), RAM 15,8 GB, Python 3.13.12 (`pandas 2.2.3`, `polars 1.44.2`, `dask 2026.8.0`, `pyarrow 22.0.0`).
- Setiap kombinasi dijalankan dalam **subprocess terisolasi** pada kondisi *warm cache* dengan `1` warm-up dan `5` pengulangan terukur.
- Folder `data/` sengaja tidak disertakan di repositori (`.gitignore`); jalankan `python generate_data.py` untuk mereproduksi dataset yang identik.
