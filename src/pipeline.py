"""
Modul 4: Pipeline & Output.

Orkestrasi end-to-end: load master + real data -> jalankan matching ->
split hasil per kategori error -> simpan sebagai file CSV terpisah.

Jalankan dari root proyek:
    python src/pipeline.py --config config/config.yaml
"""

from __future__ import annotations

import argparse
import os
import time

import polars as pl
import yaml

from matcher import MatchConfig, run_matching

# Mapping level_error -> nama file output
OUTPUT_FILE_MAP = {
    "NONE": "benar.csv",
    "KODE_POS_SALAH": "salah_kode_pos.csv",
    "KECAMATAN_SALAH": "salah_kecamatan.csv",
    "KELURAHAN_SALAH": "salah_kelurahan.csv",
    "KOMBINASI": "salah_kombinasi.csv",
    "KOTA_TIDAK_DITEMUKAN": "tidak_ditemukan.csv",
}


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_and_save_outputs(result_df: pl.DataFrame, output_dir: str) -> dict[str, int]:
    """Split berdasarkan kolom `level_error` dan simpan sebagai file terpisah.

    Semua file tetap menyertakan row_id asli + skor fuzzy per level untuk audit manual.
    Return dict ringkasan {nama_file: jumlah_baris} untuk logging.
    """
    os.makedirs(output_dir, exist_ok=True)
    summary: dict[str, int] = {}

    for level, filename in OUTPUT_FILE_MAP.items():
        subset = result_df.filter(pl.col("level_error") == level)
        path = os.path.join(output_dir, filename)
        subset.write_csv(path)
        summary[filename] = subset.height

    # Tangkap sisa level_error yang belum termapping (safety net) -> file lain-lain
    known_levels = set(OUTPUT_FILE_MAP.keys())
    other = result_df.filter(~pl.col("level_error").is_in(list(known_levels)))
    if other.height > 0:
        path = os.path.join(output_dir, "lainnya.csv")
        other.write_csv(path)
        summary["lainnya.csv"] = other.height

    return summary


def main(config_path: str = "config/config.yaml") -> pl.DataFrame:
    cfg = load_config(config_path)

    t0 = time.time()
    master_df = pl.read_csv(cfg["master_path"])
    real_df = pl.read_csv(cfg["real_input_path"])
    print(f"[pipeline] Loaded master ({master_df.height} baris), real ({real_df.height} baris)")

    match_cfg = MatchConfig(**cfg["matching"])
    result_df = run_matching(real_df, master_df, match_cfg)
    t1 = time.time()
    print(f"[pipeline] Matching selesai dalam {t1 - t0:.2f} detik")

    summary = split_and_save_outputs(result_df, output_dir=cfg["output_dir"])
    print("[pipeline] Ringkasan output:")
    for filename, count in summary.items():
        print(f"  - {filename}: {count} baris")

    return result_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jalankan pipeline validasi kode pos/kelurahan/kecamatan/kota")
    parser.add_argument("--config", default="config/config.yaml", help="Path ke config.yaml")
    args = parser.parse_args()
    main(args.config)
