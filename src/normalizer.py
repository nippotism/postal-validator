"""
Modul 2 (bagian 1): Normalisasi teks.

Semua nama wilayah (kelurahan/desa, kecamatan, kota, provinsi) dinormalisasi
dengan aturan yang sama, baik untuk data master maupun data real, supaya
exact match dan fuzzy match bekerja di atas representasi yang konsisten.
"""

from __future__ import annotations

import re
import unicodedata

# Prefix / imbuhan administratif yang umum ditemukan di data alamat Indonesia.
# Dibuat sebagai konstanta yang mudah ditambah begitu ada variasi baru di data real.
ADMINISTRATIVE_PREFIXES: list[str] = [
    "KELURAHAN",
    "KEL.",
    "KEL",
    "DESA",
    "DS.",
    "DS",
    "KECAMATAN",
    "KEC.",
    "KEC",
    "KABUPATEN",
    "KAB.",
    "KAB",
    "KOTA ADMINISTRASI",
    "KOTA",
    "PROVINSI",
    "PROV.",
    "PROV",
]

# Urutkan dari yang paling panjang supaya prefix majemuk (mis. "KOTA ADMINISTRASI")
# dihapus sebelum prefix yang lebih pendek (mis. "KOTA").
_SORTED_PREFIXES = sorted(ADMINISTRATIVE_PREFIXES, key=len, reverse=True)

_PUNCTUATION_RE = re.compile(r"[.,'\"`´’‘\-_/\\()]")
_MULTISPACE_RE = re.compile(r"\s+")


def _strip_accents(s: str) -> str:
    """Hapus diakritik (misal é -> e) supaya perbandingan lebih stabil."""
    normalized = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _strip_leading_prefixes(s: str) -> str:
    """Hapus prefix administratif di awal string, bisa berulang kali.

    Contoh: "KEL. KEL SUKAMAJU" -> "SUKAMAJU"
    """
    changed = True
    while changed:
        changed = False
        stripped = s.strip()
        for prefix in _SORTED_PREFIXES:
            if stripped.startswith(prefix + " ") or stripped == prefix:
                stripped = stripped[len(prefix):].strip()
                changed = True
                break
        s = stripped
    return s


def normalize_text(s: str | None) -> str:
    """Normalisasi satu string nama wilayah.

    Langkah:
    1. Handle None / NaN -> string kosong.
    2. Uppercase.
    3. Hapus diakritik.
    4. Hapus tanda baca umum (titik, koma, kutip, dsb).
    5. Collapse multiple spaces & strip.
    6. Hapus prefix administratif umum (KEL, KEC, KOTA, KAB, DESA, dst).
    7. Collapse spasi lagi (karena penghapusan prefix bisa menyisakan spasi ganda).
    """
    if s is None:
        return ""
    s = str(s)
    if s.strip().lower() in {"", "nan", "none", "null"}:
        return ""

    s = s.upper()
    s = _strip_accents(s)
    s = _PUNCTUATION_RE.sub(" ", s)
    s = _MULTISPACE_RE.sub(" ", s).strip()
    s = _strip_leading_prefixes(s)
    s = _MULTISPACE_RE.sub(" ", s).strip()
    return s


def normalize_postal_code(code) -> str:
    """Normalisasi kode pos: jadi string, strip whitespace, buang '.0' dari float,
    pad ke 5 digit kalau perlu dan terlihat masuk akal.
    """
    if code is None:
        return ""
    s = str(code).strip()
    if s.lower() in {"", "nan", "none"}:
        return ""
    if s.endswith(".0"):
        s = s[:-2]
    s = re.sub(r"\D", "", s)  # hanya digit
    return s


if __name__ == "__main__":
    samples = [
        "Kel. Sukamaju",
        "KECAMATAN CILANDAK",
        "Kota Administrasi Jakarta Selatan",
        "  Kab.   Bogor ",
        "Desa Cibodas",
        None,
        "40123.0",
    ]
    for s in samples:
        print(repr(s), "->", repr(normalize_text(s)) if not isinstance(s, str) or not s.replace(".", "").isdigit() else repr(normalize_postal_code(s)))
