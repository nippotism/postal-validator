"""
Modul 2 (bagian 2): Index builder.

Membangun struktur lookup dari master data supaya:
1. Exact match bisa dilakukan lewat dict O(1) / join Polars.
2. Fuzzy match tidak pernah dilakukan all-vs-all ke seluruh master --
   selalu dipersempit (blocking) ke kota -> kecamatan yang relevan.

Struktur ini dibangun SEKALI di awal pipeline, bukan per baris.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

from normalizer import normalize_postal_code, normalize_text


@dataclass
class MasterIndices:
    """Kumpulan struktur lookup yang dibangun dari master_df."""

    # (norm_city, norm_dis, norm_subdis) -> baris master (dict lengkap)
    exact_lookup: dict[tuple[str, str, str], dict] = field(default_factory=dict)

    # list of (city_id, norm_city_name) -- unique per kota, untuk fuzzy match kota
    city_candidates: list[tuple[str, str]] = field(default_factory=list)

    # city_id -> list of (dis_id, norm_dis_name)
    dis_by_city: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    # dis_id -> list of (subdis_id, norm_subdis_name, postal_code)
    subdis_by_dis: dict[str, list[tuple[str, str, str]]] = field(default_factory=dict)

    # lookup cepat: subdis_id -> baris master lengkap (dict)
    subdis_by_id: dict[str, dict] = field(default_factory=dict)

    # city_name asli (belum dinormalisasi) per city_id, untuk keperluan display/debug
    city_display_name: dict[str, str] = field(default_factory=dict)
    dis_display_name: dict[str, str] = field(default_factory=dict)
    subdis_display_name: dict[str, str] = field(default_factory=dict)


def build_indices(
    master_df: pl.DataFrame,
    subdis_id_col: str = "subdis_id",
    dis_id_col: str = "dis_id",
    city_id_col: str = "city_id",
    subdis_name_col: str = "subdis_name",
    dis_name_col: str = "dis_name",
    city_name_col: str = "city_name",
    postal_code_col: str = "postal_code",
) -> MasterIndices:
    """Bangun semua struktur lookup dari master_df dalam satu pass.

    Kompleksitas: O(n_master), dijalankan sekali saja per run pipeline.
    """
    idx = MasterIndices()

    seen_cities: set[str] = set()
    seen_dis: set[tuple[str, str]] = set()

    rows = master_df.select(
        [
            subdis_id_col,
            dis_id_col,
            city_id_col,
            subdis_name_col,
            dis_name_col,
            city_name_col,
            postal_code_col,
        ]
    ).to_dicts()

    for row in rows:
        subdis_id = str(row[subdis_id_col])
        dis_id = str(row[dis_id_col])
        city_id = str(row[city_id_col])

        norm_subdis = normalize_text(row[subdis_name_col])
        norm_dis = normalize_text(row[dis_name_col])
        norm_city = normalize_text(row[city_name_col])
        postal_code = normalize_postal_code(row[postal_code_col])

        full_row = {
            "subdis_id": subdis_id,
            "dis_id": dis_id,
            "city_id": city_id,
            "subdis_name": row[subdis_name_col],
            "dis_name": row[dis_name_col],
            "city_name": row[city_name_col],
            "postal_code": postal_code,
            "norm_subdis": norm_subdis,
            "norm_dis": norm_dis,
            "norm_city": norm_city,
        }

        # --- exact lookup ---
        idx.exact_lookup[(norm_city, norm_dis, norm_subdis)] = full_row

        # --- city candidates (unique) ---
        if city_id not in seen_cities:
            seen_cities.add(city_id)
            idx.city_candidates.append((city_id, norm_city))
            idx.city_display_name[city_id] = row[city_name_col]

        # --- dis_by_city (unique per city) ---
        if (city_id, dis_id) not in seen_dis:
            seen_dis.add((city_id, dis_id))
            idx.dis_by_city.setdefault(city_id, []).append((dis_id, norm_dis))
            idx.dis_display_name[dis_id] = row[dis_name_col]

        # --- subdis_by_dis ---
        idx.subdis_by_dis.setdefault(dis_id, []).append((subdis_id, norm_subdis, postal_code))
        idx.subdis_display_name[subdis_id] = row[subdis_name_col]

        # --- subdis_by_id ---
        idx.subdis_by_id[subdis_id] = full_row

    return idx


if __name__ == "__main__":
    demo = pl.DataFrame(
        {
            "postal_id": [1, 2, 3],
            "subdis_id": ["S1", "S2", "S3"],
            "dis_id": ["D1", "D1", "D2"],
            "city_id": ["C1", "C1", "C1"],
            "prov_id": ["P1", "P1", "P1"],
            "postal_code": ["40123", "40124", "40200"],
            "subdis_name": ["Sukamaju", "Sukajadi", "Cibodas"],
            "dis_name": ["Cilandak", "Cilandak", "Cibeunying"],
            "city_name": ["Jakarta Selatan", "Jakarta Selatan", "Jakarta Selatan"],
            "prov_name": ["DKI Jakarta", "DKI Jakarta", "DKI Jakarta"],
        }
    )
    indices = build_indices(demo)
    print("city_candidates:", indices.city_candidates)
    print("dis_by_city:", indices.dis_by_city)
    print("subdis_by_dis:", indices.subdis_by_dis)
    print("exact_lookup keys:", list(indices.exact_lookup.keys()))
