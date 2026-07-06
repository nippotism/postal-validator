"""
Test: bandingkan hasil matcher terhadap ground truth dari dummy_generated.csv.

Jalankan dari root proyek:
    PYTHONPATH=src python -m pytest tests/ -v
atau langsung:
    PYTHONPATH=src python tests/test_matcher_accuracy.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import polars as pl
import pytest

from matcher import MatchConfig, run_matching

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# Mapping level_error hasil matcher -> kategori expected_error_level di ground truth.
# Matcher tidak membedakan "BENAR sempurna" vs "BENAR via fuzzy (typo)" dalam level_error
# (keduanya jadi "NONE"), jadi kita satukan NONE & TYPO_ONLY jadi satu kelompok "benar".
LEVEL_MAP = {
    "NONE": {"NONE", "TYPO_ONLY"},
    "KODE_POS_SALAH": {"POSTAL_CODE"},
    "KECAMATAN_SALAH": {"DISTRICT", "COMBINATION"},
    "KELURAHAN_SALAH": {"SUBDISTRICT", "DISTRICT", "COMBINATION"},
    "KOTA_TIDAK_DITEMUKAN": {"COMBINATION"},
}


def _load_data():
    master_df = pl.read_csv(os.path.join(DATA_DIR, "master_postal.csv"))
    dummy_df = pl.read_csv(os.path.join(DATA_DIR, "dummy_generated.csv"))
    return master_df, dummy_df


@pytest.fixture(scope="module")
def matching_result():
    master_df, dummy_df = _load_data()
    real_df = dummy_df.select(
        ["row_id", "subdis_name", "dis_name", "city_name", "prov_name", "postal_code"]
    )
    config = MatchConfig()
    result_df = run_matching(real_df, master_df, config)
    return result_df.join(
        dummy_df.select(["row_id", "expected_status", "expected_error_level", pl.col("true_subdis_id").cast(pl.Utf8)]),
        on="row_id",
    )


def test_data_files_exist():
    master_df, dummy_df = _load_data()
    assert master_df.height > 0, "master_postal.csv kosong / tidak ditemukan"
    assert dummy_df.height > 0, "dummy_generated.csv kosong / tidak ditemukan. Jalankan notebook 01 dulu."


def test_status_accuracy(matching_result):
    """Akurasi klasifikasi BENAR vs SALAH secara keseluruhan."""
    correct = matching_result.filter(pl.col("status") == pl.col("expected_status")).height
    total = matching_result.height
    accuracy = correct / total
    print(f"\n[test_status_accuracy] Akurasi status BENAR/SALAH: {accuracy:.2%} ({correct}/{total})")
    assert accuracy > 0.90, f"Akurasi status terlalu rendah: {accuracy:.2%}"


def test_subdis_id_recall(matching_result):
    """Untuk baris yang seharusnya masih bisa diidentifikasi kelurahannya (bukan
    kesalahan kota total), matcher harus berhasil menemukan true_subdis_id yang benar
    -- ini yang paling penting karena jadi basis penentuan level_error & postal code.
    """
    identifiable = matching_result.filter(pl.col("expected_error_level") != "COMBINATION")
    found_correct = identifiable.filter(
        pl.col("matched_subdis_id") == pl.col("true_subdis_id")
    ).height
    total = identifiable.height
    recall = found_correct / total if total else 0
    print(f"\n[test_subdis_id_recall] Recall pencocokan subdis_id: {recall:.2%} ({found_correct}/{total})")
    assert recall > 0.85, f"Recall pencocokan subdis_id terlalu rendah: {recall:.2%}"


def test_confusion_matrix(matching_result):
    """Cetak confusion matrix level_error (hasil) vs expected_error_level (ground truth)
    untuk membantu debugging kategori yang sering meleset.
    """
    pairs = matching_result.select(["level_error", "expected_error_level"]).to_dicts()
    matrix: dict[tuple[str, str], int] = {}
    for p in pairs:
        key = (p["expected_error_level"], p["level_error"])
        matrix[key] = matrix.get(key, 0) + 1

    print("\n[test_confusion_matrix] expected_error_level -> level_error (hasil matcher):")
    for (expected, actual), count in sorted(matrix.items()):
        print(f"  {expected:15s} -> {actual:25s} : {count}")

    # Tidak ada assertion keras di sini -- ini murni untuk observasi manual.
    assert len(matrix) > 0


def test_typo_only_still_recognized_as_correct_entity(matching_result):
    """Baris dengan typo ringan (expected_error_level == TYPO_ONLY) seharusnya tetap
    dikenali sebagai entitas yang benar oleh fuzzy matcher (level_error == NONE),
    karena inti dari fuzzy matching adalah mentoleransi typo, bukan exact match kaku.
    """
    typo_rows = matching_result.filter(pl.col("expected_error_level") == "TYPO_ONLY")
    if typo_rows.height == 0:
        pytest.skip("Tidak ada baris TYPO_ONLY di dummy data untuk kondisi seed ini")

    recognized = typo_rows.filter(pl.col("level_error") == "NONE").height
    total = typo_rows.height
    rate = recognized / total
    print(f"\n[test_typo] Typo tetap dikenali benar: {rate:.2%} ({recognized}/{total})")
    assert rate > 0.80, f"Tingkat toleransi typo terlalu rendah: {rate:.2%}"


if __name__ == "__main__":
    # Mode standalone tanpa pytest, untuk debugging cepat.
    master_df, dummy_df = _load_data()
    real_df = dummy_df.select(
        ["row_id", "subdis_name", "dis_name", "city_name", "prov_name", "postal_code"]
    )
    config = MatchConfig()
    result_df = run_matching(real_df, master_df, config)
    joined = result_df.join(
        dummy_df.select(["row_id", "expected_status", "expected_error_level", pl.col("true_subdis_id").cast(pl.Utf8)]),
        on="row_id",
    )

    correct = joined.filter(pl.col("status") == pl.col("expected_status")).height
    total = joined.height
    print(f"Akurasi status: {correct}/{total} = {correct/total:.2%}")

    found_correct = joined.filter(pl.col("matched_subdis_id") == pl.col("true_subdis_id")).height
    print(f"Recall subdis_id: {found_correct}/{total} = {found_correct/total:.2%}")
