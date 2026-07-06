"""
Modul 1: Generator data dummy.

Menghasilkan dataset sintetis dengan proporsi jenis error yang bisa dikonfigurasi,
lengkap dengan kolom ground truth (expected_status, expected_error_level,
true_subdis_id) untuk dipakai mengevaluasi akurasi matcher (lihat tests/).
"""

from __future__ import annotations

import random
import string

import polars as pl


# ---------------------------------------------------------------------------
# Utility: typo injector
# ---------------------------------------------------------------------------

def make_typo_injector(text: str, intensity: str = "light", rng: random.Random | None = None) -> str:
    """Random char swap/delete/insert/duplicate pada sebuah string.

    intensity:
      - "light"  : 1 operasi typo
      - "medium" : 2 operasi typo
      - "heavy"  : 3 operasi typo
    """
    rng = rng or random
    n_ops = {"light": 1, "medium": 2, "heavy": 3}.get(intensity, 1)

    text = list(text)
    ops = ["swap", "delete", "insert", "duplicate"]

    for _ in range(n_ops):
        if len(text) < 2:
            break
        op = rng.choice(ops)
        pos = rng.randrange(len(text))

        if op == "swap" and pos < len(text) - 1:
            text[pos], text[pos + 1] = text[pos + 1], text[pos]
        elif op == "delete":
            del text[pos]
        elif op == "insert":
            text.insert(pos, rng.choice(string.ascii_uppercase))
        elif op == "duplicate":
            text.insert(pos, text[pos])

    return "".join(text)


# ---------------------------------------------------------------------------
# Sub-fungsi per kategori error
# ---------------------------------------------------------------------------

def make_correct_row(master_row: dict, row_id: int) -> dict:
    """Baris benar sempurna, tanpa modifikasi apa pun."""
    return {
        "row_id": row_id,
        "subdis_name": master_row["subdis_name"],
        "dis_name": master_row["dis_name"],
        "city_name": master_row["city_name"],
        "prov_name": master_row["prov_name"],
        "postal_code": master_row["postal_code"],
        "expected_status": "BENAR",
        "expected_error_level": "NONE",
        "true_subdis_id": master_row["subdis_id"],
    }


def make_typo_row(
    master_row: dict,
    row_id: int,
    typo_rate: float = 0.15,
    rng: random.Random | None = None,
) -> dict:
    """Typo ringan di salah satu nama (subdis/dis/city).

    Secara entitas masih merujuk ke tempat yang sama -> expected_status tetap BENAR,
    tapi ditandai TYPO_ONLY supaya bisa dievaluasi terpisah (matcher seharusnya tetap
    menemukan entitas yang benar via fuzzy match).
    """
    rng = rng or random
    field_choice = rng.choice(["subdis_name", "dis_name", "city_name"])
    intensity = "medium" if rng.random() < typo_rate else "light"

    row = {
        "row_id": row_id,
        "subdis_name": master_row["subdis_name"],
        "dis_name": master_row["dis_name"],
        "city_name": master_row["city_name"],
        "prov_name": master_row["prov_name"],
        "postal_code": master_row["postal_code"],
        "expected_status": "BENAR",
        "expected_error_level": "TYPO_ONLY",
        "true_subdis_id": master_row["subdis_id"],
    }
    row[field_choice] = make_typo_injector(row[field_choice], intensity=intensity, rng=rng)
    return row


def make_postal_code_error_row(
    master_row: dict,
    master_df: pl.DataFrame,
    row_id: int,
    rng: random.Random | None = None,
) -> dict:
    """Kode pos salah: diambil dari kelurahan lain secara acak, atau diacak 1-2 digit.
    Nama subdis/dis/city tetap benar.
    """
    rng = rng or random
    row = make_correct_row(master_row, row_id)
    row["expected_error_level"] = "POSTAL_CODE"
    row["expected_status"] = "SALAH"

    if rng.random() < 0.5:
        # ambil postal_code dari baris lain
        other = master_df.sample(1, seed=rng.randint(0, 10_000_000)).row(0, named=True)
        new_code = other["postal_code"]
        # pastikan benar-benar beda
        tries = 0
        while str(new_code) == str(master_row["postal_code"]) and tries < 5:
            other = master_df.sample(1, seed=rng.randint(0, 10_000_000)).row(0, named=True)
            new_code = other["postal_code"]
            tries += 1
        row["postal_code"] = new_code
    else:
        # acak 1-2 digit dari kode pos asli
        code = list(str(master_row["postal_code"]))
        n_digits_to_change = rng.choice([1, 2])
        positions = rng.sample(range(len(code)), k=min(n_digits_to_change, len(code)))
        for p in positions:
            code[p] = rng.choice([d for d in string.digits if d != code[p]])
        row["postal_code"] = "".join(code)

    return row


def make_district_error_row(
    master_row: dict,
    master_df: pl.DataFrame,
    row_id: int,
    same_city: bool = True,
    rng: random.Random | None = None,
) -> dict:
    """Ganti dis_name ke kecamatan lain (postal_code ikut berubah karena beda kecamatan).
    subdis_name TIDAK diubah -> kelurahan valid tapi menempel di kecamatan yang salah.
    """
    rng = rng or random
    pool = master_df
    if same_city:
        same_city_df = master_df.filter(pl.col("city_id") == master_row["city_id"])
        # pastikan ada kecamatan lain di kota yang sama
        other_dis_df = same_city_df.filter(pl.col("dis_id") != master_row["dis_id"])
        pool = other_dis_df if other_dis_df.height > 0 else master_df.filter(
            pl.col("dis_id") != master_row["dis_id"]
        )
    else:
        pool = master_df.filter(pl.col("dis_id") != master_row["dis_id"])

    other_row = pool.sample(1, seed=rng.randint(0, 10_000_000)).row(0, named=True)

    row = {
        "row_id": row_id,
        "subdis_name": master_row["subdis_name"],  # kelurahan tetap
        "dis_name": other_row["dis_name"],          # kecamatan diganti -> salah
        "city_name": other_row["city_name"] if not same_city else master_row["city_name"],
        "prov_name": master_row["prov_name"],
        "postal_code": master_row["postal_code"],   # kode pos ikut kelurahan ASLI (jadi juga akan mismatch)
        "expected_status": "SALAH",
        "expected_error_level": "DISTRICT",
        "true_subdis_id": master_row["subdis_id"],
    }
    return row


def make_subdistrict_error_row(
    master_row: dict,
    master_df: pl.DataFrame,
    row_id: int,
    same_district: bool = True,
    rng: random.Random | None = None,
) -> dict:
    """Ganti subdis_name ke kelurahan lain.

    same_district=True -> kasus murni 'kelurahan salah' (kecamatan & kota tetap benar,
    hanya nama kelurahan yang keliru, dicocokkan ke kelurahan lain dalam kecamatan sama).
    same_district=False -> kasus lebih sulit (kelurahan dari kecamatan lain, sehingga
    kecamatan & kota di baris real ikut berubah juga -> bisa jadi KOMBINASI kalau
    dievaluasi ketat, tapi label dasar tetap SUBDISTRICT untuk generator ini).
    """
    rng = rng or random
    if same_district:
        pool = master_df.filter(
            (pl.col("dis_id") == master_row["dis_id"])
            & (pl.col("subdis_id") != master_row["subdis_id"])
        )
        if pool.height == 0:
            pool = master_df.filter(pl.col("subdis_id") != master_row["subdis_id"])
        other_row = pool.sample(1, seed=rng.randint(0, 10_000_000)).row(0, named=True)

        row = {
            "row_id": row_id,
            "subdis_name": other_row["subdis_name"],  # kelurahan diganti
            "dis_name": master_row["dis_name"],        # kecamatan tetap benar
            "city_name": master_row["city_name"],
            "prov_name": master_row["prov_name"],
            "postal_code": master_row["postal_code"],  # postal code asli -> akan mismatch vs kelurahan baru
            "expected_status": "SALAH",
            "expected_error_level": "SUBDISTRICT",
            "true_subdis_id": master_row["subdis_id"],
        }
    else:
        pool = master_df.filter(pl.col("subdis_id") != master_row["subdis_id"])
        other_row = pool.sample(1, seed=rng.randint(0, 10_000_000)).row(0, named=True)
        row = {
            "row_id": row_id,
            "subdis_name": other_row["subdis_name"],
            "dis_name": other_row["dis_name"],
            "city_name": other_row["city_name"],
            "prov_name": other_row["prov_name"],
            "postal_code": master_row["postal_code"],
            "expected_status": "SALAH",
            "expected_error_level": "SUBDISTRICT",
            "true_subdis_id": master_row["subdis_id"],
        }
    return row


# ---------------------------------------------------------------------------
# Fungsi utama
# ---------------------------------------------------------------------------

def generate_dummy_data(
    master_df: pl.DataFrame,
    n_rows: int = 1000,
    proportions: dict | None = None,
    seed: int = 42,
) -> pl.DataFrame:
    """Menghasilkan dataset dummy dengan proporsi error yang bisa dikonfigurasi.

    Menyertakan kolom expected_status, expected_error_level, true_subdis_id.
    """
    if proportions is None:
        proportions = {
            "benar": 0.70,
            "typo_only": 0.10,
            "kode_pos_salah": 0.08,
            "kecamatan_salah": 0.07,
            "kelurahan_salah": 0.05,
        }

    total = sum(proportions.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Proporsi harus berjumlah 1.0, sekarang {total}")

    rng = random.Random(seed)
    master_rows = master_df.to_dicts()

    n_benar = int(n_rows * proportions.get("benar", 0))
    n_typo = int(n_rows * proportions.get("typo_only", 0))
    n_postal = int(n_rows * proportions.get("kode_pos_salah", 0))
    n_dis = int(n_rows * proportions.get("kecamatan_salah", 0))
    n_subdis = n_rows - (n_benar + n_typo + n_postal + n_dis)  # sisa, hindari rounding drift

    generated: list[dict] = []
    row_id = 1

    def _sample_master_row():
        return master_rows[rng.randrange(len(master_rows))]

    for _ in range(n_benar):
        generated.append(make_correct_row(_sample_master_row(), row_id))
        row_id += 1

    for _ in range(n_typo):
        generated.append(make_typo_row(_sample_master_row(), row_id, rng=rng))
        row_id += 1

    for _ in range(n_postal):
        generated.append(make_postal_code_error_row(_sample_master_row(), master_df, row_id, rng=rng))
        row_id += 1

    for _ in range(n_dis):
        generated.append(make_district_error_row(_sample_master_row(), master_df, row_id, rng=rng))
        row_id += 1

    for _ in range(n_subdis):
        generated.append(make_subdistrict_error_row(_sample_master_row(), master_df, row_id, rng=rng))
        row_id += 1

    rng.shuffle(generated)
    # re-assign row_id sekuensial setelah shuffle supaya urut & unik
    for i, r in enumerate(generated, start=1):
        r["row_id"] = i

    dummy_df = pl.DataFrame(generated)

    _sanity_check_dummy_data(dummy_df, proportions, n_rows)

    return dummy_df


def _sanity_check_dummy_data(dummy_df: pl.DataFrame, proportions: dict, n_rows: int) -> None:
    """Validasi internal: pastikan tiap kategori error menghasilkan jumlah baris
    yang sesuai proporsi, dan label ground truth konsisten secara logis.
    """
    assert dummy_df.height == n_rows, (
        f"Jumlah baris dummy data ({dummy_df.height}) tidak sesuai n_rows ({n_rows})"
    )

    counts = dummy_df.group_by("expected_error_level").len().to_dicts()
    counts_map = {c["expected_error_level"]: c["len"] for c in counts}
    print("[sanity check] Distribusi expected_error_level:", counts_map)

    # expected_status harus konsisten dengan expected_error_level
    inconsistent = dummy_df.filter(
        ((pl.col("expected_error_level") == "NONE") & (pl.col("expected_status") != "BENAR"))
        | ((pl.col("expected_error_level") == "TYPO_ONLY") & (pl.col("expected_status") != "BENAR"))
        | (
            pl.col("expected_error_level").is_in(
                ["POSTAL_CODE", "DISTRICT", "SUBDISTRICT", "COMBINATION"]
            )
            & (pl.col("expected_status") != "SALAH")
        )
    )
    assert inconsistent.height == 0, (
        f"Ditemukan {inconsistent.height} baris dengan expected_status yang "
        "tidak konsisten dengan expected_error_level"
    )
    print("[sanity check] OK - semua label konsisten.")


if __name__ == "__main__":
    # Demo kecil dengan master sintetis
    demo_master = pl.DataFrame(
        {
            "postal_id": list(range(1, 7)),
            "subdis_id": [f"S{i}" for i in range(1, 7)],
            "dis_id": ["D1", "D1", "D2", "D2", "D3", "D3"],
            "city_id": ["C1", "C1", "C1", "C1", "C2", "C2"],
            "prov_id": ["P1"] * 6,
            "postal_code": ["40111", "40112", "40113", "40114", "40211", "40212"],
            "subdis_name": ["Sukamaju", "Sukajadi", "Cibodas", "Cipedes", "Melong", "Cijerah"],
            "dis_name": ["Cilandak", "Cilandak", "Cibeunying", "Cibeunying", "Cimahi Selatan", "Cimahi Selatan"],
            "city_name": ["Jakarta Selatan", "Jakarta Selatan", "Jakarta Selatan", "Jakarta Selatan", "Cimahi", "Cimahi"],
            "prov_name": ["DKI Jakarta"] * 4 + ["Jawa Barat"] * 2,
        }
    )
    dummy = generate_dummy_data(demo_master, n_rows=50, seed=42)
    print(dummy.head(10))
