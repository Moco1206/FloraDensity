# ARCHITECTURE.md — Topologi Sistem & Infrastruktur FloraDensity

> **Tier 2 Context:** Arsitektur tingkat tinggi, *tech stack*, alur kerja *hybrid* (Lokal vs Google Colab), struktur kode, dan integrasi eksternal. Untuk aturan global & Git, lihat `AGENTS.md`.

## 1. Gambaran Umum Sistem
**FloraDensity** adalah prototipe sistem *3-Shot Class-Agnostic Plant Counting* berbasis estimasi *density map* yang mengadaptasi protokol benchmark TPC-268 (CVPR 2026 Oral). Sistem dibagi menjadi dua subsistem terintegrasi yang berbagi modul inti (`src/`):
1. **Aplikasi Demo Interaktif (`app.py`):** Antarmuka web untuk unggah gambar, anotasi 1–3 kotak *exemplar*, dan estimasi jumlah + *overlay density map* secara instan (spesifikasi di `docs/specs/02-interactive-plant-counter.md`).
2. **Evaluator Benchmark Otomatis (`scripts/run_benchmark.py`):** Pipeline CLI/Colab untuk evaluasi batch pada subset TPC-268, agregasi metrik per organ, dan ekspor analisis kasus gagal (spesifikasi di `docs/specs/03-benchmark-and-error-analysis.md`).

## 2. Tech Stack
* **Bahasa:** Python `3.10` atau `3.11`.
* **Deep Learning Framework:** PyTorch (`torch`, `torchvision`) — kompatibel CPU (lokal) dan CUDA (Google Colab T4).
* **Model Pre-trained Utama:** **LOCA** (*Low-Shot Object Counting Network*, backbone ResNet-50, bobot *pre-trained* FSC-147).
  * *Fallback Model:* **SAFECount** (backbone ResNet-18) apabila memori lokal/Colab tidak mencukupi.
* **Pengolahan Citra & Visualisasi:** `opencv-python-headless`, `Pillow`, `numpy`, `matplotlib`, `scipy`.
* **Analisis Data & Metrik:** `pandas`, `scikit-learn`.
* **Antarmuka Web (UI):** **Gradio** (`gradio >= 4.0`) karena mendukung input gambar/kotak interaktif lebih cepat dan dapat langsung di-deploy gratis ke Hugging Face Spaces. *(Alternatif cadangan: Streamlit + `streamlit-drawable-canvas` bila diperlukan kontrol layout kaku).*

## 3. Batasan Infrastruktur (Hybrid Workflow — Rp 0)
| Lingkungan | Spesifikasi Asumsi | Peran & Batasan |
| :--- | :--- | :--- |
| **Perangkat Lokal** | RAM 8–16 GB, CPU-only / GPU entry-level | Pengembangan kode, testing UI Gradio, inferensi 1 gambar sekaligus pada 5–10 mini-sampel. |
| **Google Colab (Free Tier)** | GPU NVIDIA T4 (16 GB VRAM) | Eksekusi batch `scripts/run_benchmark.py` pada subset 100–200 gambar via `git clone`. |
| **Hugging Face Spaces (Opsional)** | CPU Basic (Gratis) | Hosting demo publik untuk presentasi / portofolio LinkedIn. |

## 4. Struktur Direktori Repositori
```text
FloraDensity/
├── AGENTS.md                   # [TIER 1] Invarian global & routing map
├── BACKLOG.md                  # [TIER 3] Pelacak progres fase (1–4)
├── MASTER_BLUEPRINT.md         # [ARSIP] Rancangan induk awal
├── 3-TIER_CONTEXT.md           # [META] Standar & SOP dokumentasi
├── README.md                   # Panduan instalasi, hasil benchmark, sitasi & lisensi
├── LICENSE                     # MIT License (untuk kode buatan sendiri)
├── .gitignore                  # Mengecualikan data/, weights/, *.pt, outputs/
├── requirements.txt            # Daftar dependensi terkunci
├── app.py                      # Entry point Web UI (Gradio)
├── config.py                   # Konfigurasi path, device, seed, dan USE_MOCK_MODEL
├── docs/                       # [TIER 2] Konteks domain modular
│   ├── ARCHITECTURE.md
│   ├── DESIGN_SYSTEM.md
│   └── specs/
│       ├── 01-tpc268-data-and-schema.md
│       ├── 02-interactive-plant-counter.md
│       ├── 03-benchmark-and-error-analysis.md
│       └── 04-model-contracts-and-validation.md
├── src/                        # [TIER 3] Modul inti Computer Vision
│   ├── __init__.py
│   ├── dataset.py              # Adapter TPC-268 & penskalaan koordinat
│   ├── model_wrapper.py        # Wrapper LOCA pre-trained + Mock fallback
│   ├── visualize.py            # Generator overlay density map & kotak exemplar
│   └── metrics.py              # Kalkulasi MAE, RMSE, R2 & agregasi per organ
├── scripts/
│   └── run_benchmark.py        # Skrip evaluasi batch (Colab / CLI)
├── data/                       # (.gitignore) Subset gambar & manifest lokal
├── weights/                    # (.gitignore) Checkpoint model (.pt)
└── outputs/                    # (.gitignore) CSV benchmark & gambar error_analysis/
```

## 5. Integrasi Eksternal (100% Gratis)
1. **Repositori Dataset & Anotasi TPC-268:** `https://github.com/tiny-smart/TPC-268` (beserta tautan Hugging Face / Google Drive di README resmi untuk mengunduh subset gambar).
2. **Repositori Model Pre-trained LOCA:** Implementasi resmi LOCA (PyTorch) beserta *checkpoint* publik *pre-trained* FSC-147 (`loca_few_shot.pt`).
3. **Google Colab Notebook:** Integrasi via GitHub (`git clone https://github.com/Moco1206/FloraDensity.git`) untuk menjalankan `scripts/run_benchmark.py` di GPU T4.

*Catatan Kontrak Teknis:* Untuk detail dimensi tensor, normalisasi, dan arsitektur *Mock Mode*, lihat `docs/specs/04-model-contracts-and-validation.md`.
