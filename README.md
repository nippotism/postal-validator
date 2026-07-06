# Postal Validator

Sistem validasi kombinasi kelurahan → kecamatan → kota → kode pos terhadap data
master referensi, dengan fuzzy matching untuk mentoleransi typo, dan klasifikasi
level kesalahan (kota tidak ditemukan / kecamatan salah / kelurahan salah / kode
pos salah / kombinasi).

## Cara Pakai Cepat

```bash
pip install -r requirements.txt

# 1. Siapkan data master di data/master_postal.csv (sudah disediakan contoh sintetis)
# 2. (Opsional) generate data dummy untuk testing:
jupyter nbconvert --to notebook --execute notebooks/01_generate_dummy.ipynb

# 3. Jalankan pipeline pada data real (atau dummy sebagai simulasi):
PYTHONPATH=src python src/pipeline.py --config config/config.yaml

# 4. Jalankan test akurasi matcher terhadap ground truth dummy:
PYTHONPATH=src python -m pytest tests/ -v -s
```

Hasil validasi akan tersimpan di `outputs/`:
- `benar.csv`
- `salah_kode_pos.csv`
- `salah_kecamatan.csv`
- `salah_kelurahan.csv`
- `salah_kombinasi.csv`
- `tidak_ditemukan.csv`

## Struktur Proyek

```
postal-validator/
├── config/config.yaml          # threshold, scorer, path, nama kolom -- semua configurable
├── data/
│   ├── master_postal.csv       # data referensi (contoh sintetis, 83 baris / 5 kota)
│   ├── dummy_generated.csv     # output generator (dengan ground truth)
│   └── real_input.csv          # simulasi data real (tanpa ground truth)
├── src/
│   ├── normalizer.py           # normalisasi teks (uppercase, hapus prefix KEL/KEC/KOTA, dst)
│   ├── indexer.py              # build lookup dict dari master (untuk blocking fuzzy match)
│   ├── generator.py            # generator data dummy per kategori error + ground truth
│   ├── matcher.py               # exact pass (Polars) + cascading fuzzy pass (RapidFuzz)
│   └── pipeline.py             # orkestrasi end-to-end + split output per kategori
├── notebooks/
│   ├── 01_generate_dummy.ipynb
│   └── 02_validasi_eksplorasi.ipynb
├── outputs/                    # hasil split per kategori (di-generate oleh pipeline)
├── tests/
│   └── test_matcher_accuracy.py
└── requirements.txt
```

## Cara Kerja Matching Engine

1. **Exact match pass** (vectorized, Polars): join langsung pada
   `(norm_city, norm_dis, norm_subdis)` yang sudah dinormalisasi. Untuk data real yang
   mayoritas benar, sebagian besar baris selesai di sini tanpa fuzzy matching sama sekali.
2. **Cascading fuzzy match** (RapidFuzz `process.extractOne` + `score_cutoff`), hanya untuk
   residual dari fase 1:
   - Cari kota terbaik dari seluruh kota unik di master. Kalau skor < `city_threshold` →
     `KOTA_TIDAK_DITEMUKAN`.
   - **Blocking**: cari kecamatan terbaik **hanya di antara kecamatan milik kota
     terpilih**. Kalau skor < `dis_threshold` → `KECAMATAN_SALAH`.
   - **Blocking**: cari kelurahan terbaik **hanya di antara kelurahan milik kecamatan
     terpilih**. Kalau skor < `subdis_threshold` → `KELURAHAN_SALAH`.
   - Kalau kelurahan ketemu, bandingkan kode pos → beda jadi `KODE_POS_SALAH`, sama jadi
     `NONE` (dianggap benar, termasuk kalau tadinya cuma typo ringan).

Blocking di tiap level inilah yang membuat pipeline tetap murah di skala 700 ribu baris:
fuzzy search **tidak pernah** dilakukan ke seluruh master sekaligus, selalu dipersempit
dulu ke kota → kecamatan yang relevan.

### Keterbatasan yang perlu diketahui

Karena algoritma bersifat cascading top-down (kota → kecamatan → kelurahan), ia tidak
punya kemampuan "mencari secara global" -- kalau nama kecamatan yang salah tulis
kebetulan cocok dengan kecamatan **lain yang benar-benar ada** di kota yang sama, matcher
akan mengikuti kecamatan itu dan pencarian kelurahan berikutnya dilakukan di dalam
kecamatan yang (ternyata) salah tersebut. Hasilnya baris tersebut cenderung diklasifikasi
sebagai `KELURAHAN_SALAH` atau `KODE_POS_SALAH`, bukan `KECAMATAN_SALAH`, meskipun akar
masalahnya ada di level kecamatan. Ini adalah trade-off desain algoritma sederhana
(bukan bug) -- kalau butuh deteksi akar masalah yang lebih presisi, notebook eksplorasi
(`02_validasi_eksplorasi.ipynb`) bisa dipakai untuk melihat confusion matrix dan
menyesuaikan strategi (misalnya menambah pencarian kelurahan lintas-kecamatan sebagai
fallback opsional).

## Konfigurasi

Semua scorer & threshold ada di `config/config.yaml` / `MatchConfig`, bisa diganti tanpa
mengubah kode:

```yaml
matching:
  city_scorer: "WRatio"       # ratio | token_sort_ratio | token_set_ratio | partial_ratio | WRatio
  dis_scorer: "WRatio"
  subdis_scorer: "WRatio"
  city_threshold: 85
  dis_threshold: 85
  subdis_threshold: 85
```

## Generator Data Dummy

`src/generator.py` menghasilkan data sintetis dengan proporsi error yang bisa
dikonfigurasi (`benar`, `typo_only`, `kode_pos_salah`, `kecamatan_salah`,
`kelurahan_salah`), lengkap dengan kolom ground truth (`expected_status`,
`expected_error_level`, `true_subdis_id`) yang dipakai `tests/test_matcher_accuracy.py`
untuk mengukur akurasi matcher (precision/recall per kategori + confusion matrix).

Jalankan `notebooks/01_generate_dummy.ipynb` untuk regenerasi data dummy dengan
proporsi/seed yang berbeda.

## Performa di Skala Besar (~700.000 baris)

Lihat detail penuh di blueprint asli. Poin kunci yang sudah diimplementasikan:
- Exact pass dulu (Polars, vectorized) sebelum fuzzy pass.
- Blocking wajib di tiap level fuzzy (tidak pernah fuzzy-match all-vs-all).
- `rapidfuzz.process.extractOne` dengan `score_cutoff`.
- Index (`build_indices`) dibangun sekali di memori per run, bukan per baris.

Untuk residual fuzzy yang sangat besar (>50rb baris), pertimbangkan menambah
`multiprocessing.Pool` di `run_fuzzy_pass` (belum diimplementasikan di versi ini,
karena pada test 1000 baris residual kecil sudah cukup cepat -- tambahkan kalau
dibutuhkan setelah profiling data real).
