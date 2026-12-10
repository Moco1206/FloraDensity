# Spec 03: Automated Benchmark Evaluator & Error Analysis

> **Tier 2 Context (Vertical Slice):** Sumber kebenaran tunggal (*SSOT*) untuk pipeline evaluasi batch (`scripts/run_benchmark.py`), rumus metrik evaluasi ($\text{MAE}$, $\text{RMSE}$, $R^2$), aturan reproduktibilitas (`seed = 42`), dan mekanisme ekspor *worst failure cases*. Modul pemilik: `src/metrics.py` dan `scripts/run_benchmark.py`.

---

## 1. Alur Eksekusi Batch (`scripts/run_benchmark.py`)
Dirancang untuk dieksekusi di **Google Colab Free Tier (GPU T4)** maupun lokal (untuk uji mini-sampel):
1. **Inisialisasi Deterministik:** Tetapkan *random seed* tetap `SEED = 42` pada `random`, `numpy`, dan `torch` (termasuk `torch.cuda.manual_seed_all(42)` bila CUDA aktif).
2. **Muat Manifest & Anotasi:** Baca daftar gambar uji dari `data/subset_manifest.json` dan metadata dari `tpc268_annotations.json` via `src/dataset.py`.
3. **Loop Inferensi 3-Shot:** Untuk setiap gambar uji, ambil 3 kotak *exemplar* bawaan anotasi, jalankan inferensi model (sesuai kontrak `docs/specs/04-model-contracts-and-validation.md`), dan catat durasi inferensi dalam milidetik (`inference_ms`).
4. **Komparasi Ground Truth:** Bandingkan estimasi prediksi $\hat{y}_i$ dengan *ground truth* $y_i = \text{len}(\text{points})$ untuk menghitung `abs_error` dan `sq_error`.
5. **Agregasi Metrik:** Hitung metrik global (seluruh subset) dan metrik terpisah per kategori organ (`fruit`, `flower`, `leaf`, dll.) menggunakan `src/metrics.py`.
6. **Ekspor Hasil & Kasus Gagal:**
   * Simpan seluruh baris evaluasi ke `outputs/benchmark_results.csv` (mengikuti skema 8 kolom di `docs/specs/01-tpc268-data-and-schema.md`).
   * Ekspor otomatis **5 gambar dengan error terbesar** (*worst failure cases*) ke `outputs/error_analysis/`.

---

## 2. Rumus Metrik Evaluasi (SSOT)
Untuk $N$ gambar uji dengan *ground truth* $y_i$, prediksi $\hat{y}_i$, dan rata-rata *ground truth* $\bar{y} = \frac{1}{N}\sum_{i=1}^{N} y_i$:

$$
\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|
$$

$$
\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}
$$

$$
R^2 = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{N} (y_i - \bar{y})^2}
$$

*Verifikasi:* Implementasi di `src/metrics.py` wajib terverifikasi konsisten dengan `scikit-learn` (`mean_absolute_error`, `root_mean_squared_error`, `r2_score`) dan mendukung agregasi `groupby("organ")` melalui `pandas`.

---

## 3. Spesifikasi Ekspor Error Analysis (Top-5 Failure Cases)
Untuk keperluan analisis akademis dan presentasi dosen:
1. Urutkan hasil evaluasi berdasarkan `abs_error` secara menurun (*descending*).
2. Ambil **5 sampel teratas** (*worst failure cases*).
3. Untuk tiap kasus, simpan visualisasi komposit ke `outputs/error_analysis/` (mis. `rank1_<image_id>.png`) yang memuat:
   * Gambar asli beserta kotak *exemplar* yang digunakan.
   * *Overlay density map* (menggunakan `src/visualize.py`).
   * Anotasi teks judul berisi: `species`, `organ`, `GT: y_i`, `Pred: y_hat_i`, dan `Abs Error`.
