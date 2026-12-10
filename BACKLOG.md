# BACKLOG.md — FloraDensity Execution Tracker

> **Tier 3 Context:** Pelacak tahapan implementasi (*Sprint Cepat*). Kerjakan fase secara berurutan; jangan lanjut ke fase berikutnya sebelum fase aktif lulus verifikasi (*Definition of Done*) dan di-*commit* sesuai aturan di `AGENTS.md`.

---

## Fase 1 — Scaffolding & Data Pipeline
*Referensi Wajib:* `docs/ARCHITECTURE.md`, `docs/specs/01-tpc268-data-and-schema.md`, `docs/specs/03-benchmark-and-error-analysis.md`

- [x] Buat struktur direktori proyek (`src/`, `scripts/`, `data/`, `weights/`, `outputs/`) dan pastikan `.gitignore` mengecualikan aset dataset/bobot/output.
- [x] Buat `requirements.txt` dengan versi pustaka utama yang terkunci.
- [x] Buat `config.py` (konfigurasi path, deteksi `device`, `SEED = 42`, dan flag `USE_MOCK_MODEL`).
- [x] Implementasikan `src/__init__.py` dan `src/dataset.py` (adapter JSON TPC-268, konversi poligon 4 titik ke `[x_min, y_min, x_max, y_max]`, dan fungsi penskalaan koordinat saat *resize*).
- [x] Implementasikan `src/metrics.py` (kalkulasi $\text{MAE}$, $\text{RMSE}$, $R^2$ global & agregasi per organ).

**Definition of Done (DoD):**
* Verifikasi pada minimal 1 gambar sampel membuktikan bahwa kotak *exemplar* tetap menempel akurat pada objek setelah citra di-*resize*.
* Unit check pada `src/metrics.py` cocok dengan kalkulasi `scikit-learn`.
* Di-*commit* ke branch fitur lalu di-*merge* ke `main`.

---

## Fase 2 — UI & Mock End-to-End
*Referensi Wajib:* `docs/DESIGN_SYSTEM.md`, `docs/specs/02-interactive-plant-counter.md`, `docs/specs/04-model-contracts-and-validation.md`

- [x] Implementasikan `src/model_wrapper.py` dengan mode `USE_MOCK_MODEL=True` (*synthetic Gaussian density map* deterministik sesuai kontrak tensor).
- [x] Implementasikan `src/visualize.py` (generator *overlay heatmap* `JET`/`TURBO`, *colorbar*, dan gambar kotak *exemplar*).
- [x] Implementasikan `app.py` (antarmuka Gradio 2 kolom: kanvas input, *Preset Examples*, slider transparansi, tombol `#16A34A`, KPI Card, hasil overlay, & accordion ringkasan benchmark).
- [x] Terapkan validasi input aman di UI (peringatan jelas tanpa *crash* jika kotak *exemplar* kosong).

**Definition of Done (DoD):**
* Aplikasi Gradio berjalan mulus di lokal (`python app.py`).
* Pengguna dapat mengunggah/memilih preset, menggambar 1–3 kotak, dan melihat estimasi jumlah + *overlay heatmap* tanpa error.
* **Target Git Tag:** `v0.1-mock-ui`

---

## Fase 3 — Integrasi Model Pre-trained (LOCA)
*Referensi Wajib:* `docs/ARCHITECTURE.md`, `docs/specs/04-model-contracts-and-validation.md`

- [x] Integrasikan arsitektur inferensi **LOCA** (backbone ResNet-50, atau fallback **SAFECount** jika memori terbatas) ke `src/model_wrapper.py`.
- [x] Pastikan pemuatan *checkpoint* FSC-147 (`weights/loca_few_shot.pt`) dijalankan strictly dengan `model.eval()` dan `torch.no_grad()`.
- [x] Nonaktifkan mode Mock (`USE_MOCK_MODEL=False`) dan verifikasi kontrak bentuk tensor (`shape`) serta normalisasi ImageNet di tiap tahap.
- [x] Uji inferensi nyata pada 3 gambar sampel tanaman (lokal/Colab) dan verifikasi kewajaran *density map* serta angka prediksi.

**Definition of Done (DoD):**
* Inferensi model LOCA asli berhasil di 3 gambar sampel tanpa mismatch dimensi atau error runtime.
* Mode Mock tetap bisa diaktifkan kembali kapan saja melalui `config.py`.

---

## Fase 4 — Batch Benchmark & Error Analysis
*Referensi Wajib:* `docs/specs/01-tpc268-data-and-schema.md`, `docs/specs/03-benchmark-and-error-analysis.md`

- [x] Implementasikan `scripts/run_benchmark.py` untuk evaluasi 3-shot otomatis dengan `seed = 42`.
- [x] Siapkan manifest subset terfokus (`data/subset_manifest.json` berisi 100 gambar nyata dari 17 spesies / 4 organ: `fruit`, `flower`, `seed`, `stoma` TPC-268 — dieksekusi lokal pada GPU RTX 4060).
- [x] Jalankan evaluasi batch secara lokal di GPU NVIDIA RTX 4060 (dan kompatibel penuh untuk Google Colab Free Tier GPU T4 via `git clone`).
- [x] Hasilkan `outputs/benchmark_results.csv` serta ekspor otomatis 5 *worst failure cases* beserta *heatmap* ke `outputs/error_analysis/`.
- [x] Perbarui ringkasan metrik di UI/accordion dan lengkapi `README.md` (cara jalan, hasil benchmark, sitasi BibTeX TPC-268 & LOCA, serta pernyataan lisensi MIT vs CC BY-NC-SA 4.0).

**Definition of Done (DoD):**
* `benchmark_results.csv` terisi lengkap sesuai skema 8 kolom dan 5 gambar kasus gagal terekspor rapi untuk presentasi dosen.
* `README.md` lengkap dan repositori `main` dalam kondisi *always runnable*.
* **Target Git Tag:** `v1.0-cvpr-benchmark`
