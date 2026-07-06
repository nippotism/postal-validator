"""
Modul 3: Matching Engine.

Fase 1 - exact match (vectorized, Polars): cocokkan langsung pada
(norm_city, norm_dis, norm_subdis) terhadap master.

Fase 2 - cascading fuzzy match (hanya untuk residual dari fase 1):
city -> dis -> subdis -> postal_code, dengan blocking di tiap level supaya
fuzzy search tidak pernah dilakukan ke seluruh master sekaligus.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from rapidfuzz import fuzz, process

from indexer import MasterIndices, build_indices
from normalizer import normalize_postal_code, normalize_text

SCORERS = {
    "ratio": fuzz.ratio,
    "token_sort_ratio": fuzz.token_sort_ratio,
    "token_set_ratio": fuzz.token_set_ratio,
    "partial_ratio": fuzz.partial_ratio,
    "WRatio": fuzz.WRatio,
}


@dataclass
class MatchConfig:
    city_scorer: str = "WRatio"
    dis_scorer: str = "WRatio"
    subdis_scorer: str = "WRatio"
    city_threshold: int = 85
    dis_threshold: int = 85
    subdis_threshold: int = 85

    def scorer_fn(self, name: str):
        if name not in SCORERS:
            raise ValueError(f"Scorer '{name}' tidak dikenal. Pilihan: {list(SCORERS)}")
        return SCORERS[name]


# ---------------------------------------------------------------------------
# Fase 1 - Exact match pass (vectorized dengan Polars)
# ---------------------------------------------------------------------------

def _add_norm_columns(
    df: pl.DataFrame,
    subdis_col: str,
    dis_col: str,
    city_col: str,
    postal_col: str,
) -> pl.DataFrame:
    return df.with_columns(
        [
            pl.col(subdis_col).map_elements(normalize_text, return_dtype=pl.Utf8).alias("_norm_subdis"),
            pl.col(dis_col).map_elements(normalize_text, return_dtype=pl.Utf8).alias("_norm_dis"),
            pl.col(city_col).map_elements(normalize_text, return_dtype=pl.Utf8).alias("_norm_city"),
            pl.col(postal_col)
            .map_elements(normalize_postal_code, return_dtype=pl.Utf8)
            .alias("_norm_postal"),
        ]
    )


def exact_match_pass(
    real_df: pl.DataFrame,
    master_df: pl.DataFrame,
    subdis_col: str = "subdis_name",
    dis_col: str = "dis_name",
    city_col: str = "city_name",
    postal_col: str = "postal_code",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Join langsung pada (norm_city, norm_dis, norm_subdis).

    Return: (matched_df berlabel BENAR/KODE_POS_SALAH, unmatched_df untuk fuzzy pass)
    """
    real_norm = _add_norm_columns(real_df, subdis_col, dis_col, city_col, postal_col)

    master_norm = master_df.with_columns(
        [
            pl.col("subdis_name").map_elements(normalize_text, return_dtype=pl.Utf8).alias("_norm_subdis"),
            pl.col("dis_name").map_elements(normalize_text, return_dtype=pl.Utf8).alias("_norm_dis"),
            pl.col("city_name").map_elements(normalize_text, return_dtype=pl.Utf8).alias("_norm_city"),
            pl.col("postal_code").map_elements(normalize_postal_code, return_dtype=pl.Utf8).alias("_master_postal"),
        ]
    ).select(
        [
            pl.col("subdis_id").cast(pl.Utf8).alias("subdis_id"),
            "_norm_subdis",
            "_norm_dis",
            "_norm_city",
            "_master_postal",
        ]
    )

    joined = real_norm.join(
        master_norm, on=["_norm_city", "_norm_dis", "_norm_subdis"], how="left"
    )

    matched_mask = joined["subdis_id"].is_not_null()
    matched = joined.filter(matched_mask)
    unmatched = joined.filter(~matched_mask).drop(["subdis_id", "_master_postal"])

    matched = matched.with_columns(
        [
            pl.when(pl.col("_norm_postal") == pl.col("_master_postal"))
            .then(pl.lit("NONE"))
            .otherwise(pl.lit("KODE_POS_SALAH"))
            .alias("level_error"),
            pl.when(pl.col("_norm_postal") == pl.col("_master_postal"))
            .then(pl.lit("BENAR"))
            .otherwise(pl.lit("SALAH"))
            .alias("status"),
            pl.col("subdis_id").alias("matched_subdis_id"),
            pl.col("_master_postal").alias("matched_postal_code"),
            pl.lit(100.0).alias("score_city"),
            pl.lit(100.0).alias("score_dis"),
            pl.lit(100.0).alias("score_subdis"),
        ]
    ).drop(["_master_postal"])

    return matched, unmatched


# ---------------------------------------------------------------------------
# Fase 2 - Cascading fuzzy match untuk residual
# ---------------------------------------------------------------------------

def fuzzy_match_row(row: dict, indices: MasterIndices, config: MatchConfig) -> dict:
    """Cascading fuzzy match satu baris: city -> dis -> subdis -> postal_code.

    row wajib punya key: _norm_city, _norm_dis, _norm_subdis, _norm_postal
    (hasil dari exact_match_pass's unmatched_df, sudah dinormalisasi).
    """
    problems_found = 0

    city_scorer = config.scorer_fn(config.city_scorer)
    dis_scorer = config.scorer_fn(config.dis_scorer)
    subdis_scorer = config.scorer_fn(config.subdis_scorer)

    result = {
        "matched_subdis_id": None,
        "matched_postal_code": None,
        "score_city": None,
        "score_dis": None,
        "score_subdis": None,
        "level_error": None,
        "status": "SALAH",
    }

    # --- Level 1: kota ---
    if not indices.city_candidates:
        result["level_error"] = "KOTA_TIDAK_DITEMUKAN"
        return result

    city_names = [c[1] for c in indices.city_candidates]
    best_city = process.extractOne(
        row["_norm_city"], city_names, scorer=city_scorer, score_cutoff=0
    )
    if best_city is None:
        result["level_error"] = "KOTA_TIDAK_DITEMUKAN"
        return result

    city_match_str, city_score, city_pos = best_city
    result["score_city"] = city_score
    if city_score < config.city_threshold:
        result["level_error"] = "KOTA_TIDAK_DITEMUKAN"
        return result

    city_id = indices.city_candidates[city_pos][0]

    # --- Level 2: kecamatan (blocking ke city_id terpilih) ---
    dis_options = indices.dis_by_city.get(city_id, [])
    if not dis_options:
        result["level_error"] = "KECAMATAN_SALAH"
        return result

    dis_names = [d[1] for d in dis_options]
    best_dis = process.extractOne(
        row["_norm_dis"], dis_names, scorer=dis_scorer, score_cutoff=0
    )
    dis_score = best_dis[1] if best_dis else 0
    result["score_dis"] = dis_score

    if best_dis is None or dis_score < config.dis_threshold:
        problems_found += 1
        result["level_error"] = "KECAMATAN_SALAH"
        return result

    dis_id = dis_options[best_dis[2]][0]

    # --- Level 3: kelurahan (blocking ke dis_id terpilih) ---
    subdis_options = indices.subdis_by_dis.get(dis_id, [])
    if not subdis_options:
        result["level_error"] = "KELURAHAN_SALAH"
        return result

    subdis_names = [s[1] for s in subdis_options]
    best_subdis = process.extractOne(
        row["_norm_subdis"], subdis_names, scorer=subdis_scorer, score_cutoff=0
    )
    subdis_score = best_subdis[1] if best_subdis else 0
    result["score_subdis"] = subdis_score

    if best_subdis is None or subdis_score < config.subdis_threshold:
        result["level_error"] = "KELURAHAN_SALAH"
        return result

    subdis_id, _, master_postal = subdis_options[best_subdis[2]]
    result["matched_subdis_id"] = subdis_id
    result["matched_postal_code"] = master_postal

    # --- Level 4: kode pos ---
    if row["_norm_postal"] != master_postal:
        result["level_error"] = "KODE_POS_SALAH"
        result["status"] = "SALAH"
        return result

    # Semua level cocok (dengan toleransi fuzzy) -> BENAR via fuzzy (typo)
    result["level_error"] = "NONE"
    result["status"] = "BENAR"
    return result


def run_fuzzy_pass(
    unmatched_df: pl.DataFrame,
    indices: MasterIndices,
    config: MatchConfig,
) -> pl.DataFrame:
    """Jalankan fuzzy_match_row untuk setiap baris residual."""
    if unmatched_df.height == 0:
        return unmatched_df.with_columns(
            [
                pl.lit(None, dtype=pl.Utf8).alias("matched_subdis_id"),
                pl.lit(None, dtype=pl.Utf8).alias("matched_postal_code"),
                pl.lit(None, dtype=pl.Float64).alias("score_city"),
                pl.lit(None, dtype=pl.Float64).alias("score_dis"),
                pl.lit(None, dtype=pl.Float64).alias("score_subdis"),
                pl.lit(None, dtype=pl.Utf8).alias("level_error"),
                pl.lit(None, dtype=pl.Utf8).alias("status"),
            ]
        )

    rows = unmatched_df.to_dicts()
    results = [fuzzy_match_row(row, indices, config) for row in rows]

    result_df = pl.DataFrame(results)
    combined = pl.concat([unmatched_df, result_df], how="horizontal_extend")
    return combined


# ---------------------------------------------------------------------------
# Orkestrasi
# ---------------------------------------------------------------------------

FINAL_COLUMNS = [
    "row_id",
    "status",
    "level_error",
    "matched_subdis_id",
    "matched_postal_code",
    "score_city",
    "score_dis",
    "score_subdis",
]


def run_matching(
    real_df: pl.DataFrame,
    master_df: pl.DataFrame,
    config: MatchConfig,
    row_id_col: str = "row_id",
) -> pl.DataFrame:
    """Orkestrasi lengkap: exact pass -> build index -> fuzzy pass -> gabungkan."""
    matched, unmatched = exact_match_pass(real_df, master_df)
    indices = build_indices(master_df)
    fuzzy_result = run_fuzzy_pass(unmatched, indices, config)

    combined = pl.concat([matched, fuzzy_result], how="diagonal")

    # pastikan semua kolom final ada meski salah satu pass kosong
    for col in FINAL_COLUMNS:
        if col not in combined.columns:
            combined = combined.with_columns(pl.lit(None).alias(col))

    result = combined.select(
        FINAL_COLUMNS + [c for c in real_df.columns if c != row_id_col]
    ).sort(row_id_col)

    return result


if __name__ == "__main__":
    master = pl.DataFrame(
        {
            "postal_id": list(range(1, 5)),
            "subdis_id": ["S1", "S2", "S3", "S4"],
            "dis_id": ["D1", "D1", "D2", "D2"],
            "city_id": ["C1", "C1", "C1", "C1"],
            "prov_id": ["P1"] * 4,
            "postal_code": ["40111", "40112", "40113", "40114"],
            "subdis_name": ["Sukamaju", "Sukajadi", "Cibodas", "Cipedes"],
            "dis_name": ["Cilandak", "Cilandak", "Cibeunying", "Cibeunying"],
            "city_name": ["Jakarta Selatan", "Jakarta Selatan", "Jakarta Selatan", "Jakarta Selatan"],
            "prov_name": ["DKI Jakarta"] * 4,
        }
    )

    real = pl.DataFrame(
        {
            "row_id": [1, 2, 3, 4],
            "subdis_name": ["Sukamaju", "Sukamaju", "Sukajad", "Cibodas"],
            "dis_name": ["Cilandak", "Cilandak", "Cilandak", "Cibeunying"],
            "city_name": ["Jakarta Selatan", "Jakarta Selatan", "Jakarta Selatan", "Jakarta Selatan"],
            "postal_code": ["40111", "99999", "40112", "40113"],
        }
    )

    cfg = MatchConfig()
    out = run_matching(real, master, cfg)
    print(out)
