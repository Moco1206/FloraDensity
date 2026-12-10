# FloraDensity

**Few-Shot Plant & Organ Counting via Density Map Estimation** — prototipe riset dan tugas akademis non-komersial (*Computer Vision Coursework*) yang mengadaptasi protokol evaluasi 3-shot **TPC-268 (CVPR 2026 Oral)** menggunakan model *pre-trained* **LOCA** (bobot FSC-147, *zero-training inference*).

---

## Fitur Utama
* **Zero-Training 3-Shot Inference (`LOCA`):** Menggunakan bobot *pre-trained* `loca_few_shot.pt` (ResNet-50 `FrozenBatchNorm2d` + Transformer Encoder + Iterative OPE) dalam mode `model.eval()` & `torch.no_grad()`.
* **Interactive Gradio Dashboard (`app.py`):** Tata letak 2 kolom bergaya *scientific dashboard* dengan kanvas anotasi 1–3 kotak *exemplar*, 3 *Preset Examples* nyata dari TPC-268, slider transparansi *overlay heatmap* (`TURBO`/`JET`) + *colorbar*, KPI Card, dan Accordion Ringkasan Benchmark.
* **Subset-First Pipeline (`scripts/download_subset.py`):** Streaming HTTP langsung dari arsip `TPC-268.tar` Hugging Face tanpa mengunduh 5.48 GB penuh ke lokal.
* **Automated Benchmark & Error Analysis (`scripts/run_benchmark.py`):** Evaluasi deterministik (`SEED = 42`), ekspor 8 kolom `outputs/benchmark_results.csv`, agregasi $\text{MAE}$, $\text{RMSE}$, $R^2$ per organ, serta ekspor otomatis 5 *worst failure cases* ke `outputs/error_analysis/`.

---

## Cara Menjalankan (Lokal — Python 3.12 + CUDA / CPU)

```powershell
# 1. Buat virtual environment Python 3.12
py -3.12 -m venv .venv

# 2. Pasang PyTorch (CUDA 12.6 untuk GPU NVIDIA) dan dependensi proyek
.\.venv\Scripts\python.exe -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -q -r requirements.txt

# 3. Unduh anotasi, streaming subset TPC-268 (100 gambar), dan bobot LOCA
.\.venv\Scripts\python.exe scripts\download_subset.py

# 4. Jalankan benchmark 3-shot & ekspor 5 worst failure cases
.\.venv\Scripts\python.exe scripts\run_benchmark.py

# 5. Luncurkan aplikasi web Gradio
.\.venv\Scripts\python.exe app.py
```

*(Opsional)* Untuk menjalankan mode *dry-run* tanpa memuat bobot `.pt`, atur `USE_MOCK_MODEL = True` di `config.py` atau aktifkan checkbox **Mode Demo / Mock Model** di UI.

---

## Ringkasan Hasil Benchmark (Subset TPC-268, 3-Shot LOCA Pre-trained FSC-147)

Dievaluasi secara lokal pada **NVIDIA GeForce RTX 4060 Laptop GPU** (`SEED = 42`, rata-rata latensi **79.80 ms/gambar**, **100 gambar nyata** dari **17 spesies** & **4 kategori organ**):

| Scope / Organ | Jumlah Sampel ($N$) | MAE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **ALL (Global)** | **100** | **14.3743** | **27.2261** | **0.0497** |
| `seed` (*Adenanthera pavonina*) | 5 | 0.9297 | 0.9797 | 0.9994 |
| `fruit` (4 spesies: *Abelmoschus*, *Abutilon*, *Acacia tortilis*, *Actinidia deliciosa*) | 24 | 5.7173 | 7.5328 | 0.6794 |
| `flower` (11 spesies) | 65 | 18.2072 | 32.8832 | -0.2497 |
| `stoma` (*Acer rubrum* — citra mikroskopi) | 6 | 18.6830 | 20.3095 | -264.1624 |

> **Catatan Error Analysis:** Evaluasi multi-organ ini memperlihatkan secara langsung fenomena *taxonomic & scale domain shift* dari bobot *pre-trained* FSC-147: LOCA bekerja sangat akurat pada organ berbatas tegas & seragam seperti **`seed`** (MAE **0.93**, $R^2 = \mathbf{0.9994}$, bahkan pada 112 biji terprediksi 111.01) dan **`fruit`** (MAE **5.72**, $R^2 = \mathbf{0.6794}$), tetapi mengalami *over-counting* ekstrem pada gugusan **`flower`** kecil yang saling tumpang tindih serta citra mikroskopi **`stoma`** (*Acer rubrum*). Visualisasi 5 kasus error terbesar terekspor otomatis di `outputs/error_analysis/`.

---

## Sitasi Resmi (BibTeX)

Jika proyek atau metodologi ini dirujuk dalam laporan akademis, wajib mencantumkan sitasi untuk dataset **TPC-268** (**CVPR 2026 Oral**, `arXiv:2603.21229`) dan model **LOCA**:

```bibtex
@inproceedings{xu2026tpc268,
  title     = {Plant Taxonomy Meets Plant Counting: A Fine-Grained, Taxonomic Dataset for Counting Hundreds of Plant Species},
  author    = {Xu, Jinyu and Hu, Tianqi and Hu, Xiaonan and Zhou, Letian and Cao, Songliang and Zhang, Meng and Lu, Hao},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Oral},
  note      = {arXiv:2603.21229},
  year      = {2026}
}

@inproceedings{dukic2023loca,
  title     = {A Low-Shot Object Counting Network With Iterative Prototype Adaptation},
  author    = {{\DJ}uki{\'c}, Nikola and Luke{\v{z}}i{\v{c}}, Alan and Zavrtanik, Vitjan and Kristan, Matej},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {18872--18881},
  year      = {2023}
}
```

---

## Lisensi & Atribusi
* **Kode Repositori FloraDensity:** Berlisensi **MIT License** (lihat [LICENSE](LICENSE)). Implementasi arsitektur inferensi pada `src/loca_arch.py` mengadaptasi arsitektur resmi dari [djukicn/loca](https://github.com/djukicn/loca).
* **Dataset TPC-268:** Berlisensi **CC BY-NC-SA 4.0** (Jinyu Xu, Tianqi Hu, Xiaonan Hu, Letian Zhou, Songliang Cao, Meng Zhang, Hao Lu — *CVPR 2026 Oral*, `arXiv:2603.21229`; hanya untuk penggunaan riset/akademis non-komersial; aset dataset dan bobot `.pt` dikecualikan dari repositori melalui `.gitignore`).
