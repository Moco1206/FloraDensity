# Spec 04: Model Contracts, Tensor Shapes, Mock Mode & Validation

> **Tier 2 Context (Vertical Slice):** Sumber kebenaran tunggal (*SSOT*) untuk kontrak bentuk tensor OpenCV $\leftrightarrow$ PyTorch, normalisasi ImageNet, spesifikasi `USE_MOCK_MODEL`, serta penanganan error (*edge cases*). Modul pemilik: `config.py` dan `src/model_wrapper.py`.

---

## 1. Kontrak Bentuk Tensor & Normalisasi (SSOT)
Setiap transisi data antara OpenCV/NumPy dan PyTorch wajib eksplisit dan mencetak `.shape` saat mode debug aktif:

| Tahap | Representasi | Bentuk (*Shape*) | Tipe Data & Rentang |
| :--- | :--- | :--- | :--- |
| Input Citra (OpenCV/PIL) | RGB `np.ndarray` | `(H, W, 3)` | `uint8`, `[0, 255]` |
| Tensor Citra (PyTorch) | Channel-first `torch.Tensor` | `(B, 3, H, W)` | `float32`, ternormalisasi ImageNet |
| Tensor Kotak Exemplar | Scaled BBoxes `torch.Tensor` | `(B, K, 4)` ($K \in \{1, 2, 3\}$) | `float32`, format `[x_min, y_min, x_max, y_max]` |
| Output Density Map (Model) | `torch.Tensor` | `(B, 1, H', W')` | `float32`, non-negatif ($\ge 0$) |
| Output Density Map (Wrapper) | `np.ndarray` | `(H', W')` | `float32`, siap dijumlahkan untuk $\hat{y}$ |

* **Konversi Kanal:** Jika citra dibaca dengan `cv2.imread` (BGR), wajib konversi `BGR -> RGB` sebelum normalisasi.
* **Normalisasi ImageNet (Wajib Eksplisit):**
  * Skalakan piksel ke $[0.0, 1.0]$ lalu normalisasi per kanal dengan:
    * `mean = [0.485, 0.456, 0.406]`
    * `std  = [0.229, 0.224, 0.225]`
* **Mode Inferensi Mutlak:** Seluruh pemanggilan model asli wajib berjalan di dalam `model.eval()` dan konteks `with torch.no_grad():`.

---

## 2. Spesifikasi Mock / Dry-Run Mode (`USE_MOCK_MODEL`)
Disediakan sebagai pengaman tenggat waktu dan sarana *testing* end-to-end cepat tanpa bobot PyTorch:
* **Konfigurasi:** Flag boolean `USE_MOCK_MODEL = True / False` didefinisikan di `config.py`.
* **Perilaku Saat `True`:**
  * `src/model_wrapper.py` tidak memuat file bobot `.pt` maupun arsitektur ResNet-50.
  * Menghasilkan **synthetic Gaussian density map** yang **deterministik** (berbasis dimensi gambar, lokasi kotak *exemplar*, dan `SEED = 42`) dengan kontrak output `(H', W')` yang identik dengan model asli.
  * Memastikan integral $\sum D(x, y)$ menghasilkan angka positif yang realistis untuk menguji UI, *overlay heatmap*, dan pipeline CSV.
* **Perilaku Saat `False`:**
  * Memuat *checkpoint* pre-trained **LOCA** (`weights/loca_few_shot.pt`, atau fallback **SAFECount**) pada perangkat `cuda` jika tersedia, atau `cpu`.

---

## 3. Validasi Input & Penanganan Error (*Edge Cases*)
Sistem wajib menangani kondisi berikut secara aman tanpa membuat aplikasi *crash*:

| Kondisi / Edge Case | Perilaku Wajib Sistem |
| :--- | :--- |
| Pengguna menekan **"Hitung Objek"** tanpa menggambar kotak *exemplar* ($K = 0$) | Tolak inferensi secara halus dan tampilkan pesan peringatan jelas di UI (jangan *crash*). |
| Pengguna menekan **"Hitung Objek"** tanpa mengunggah/memilih gambar | Tampilkan pesan instruksi untuk mengunggah foto atau memilih salah satu *Preset Examples*. |
| Pengguna menggambar lebih dari 3 kotak ($K > 3$) | Ambil 3 kotak pertama (sesuai protokol 3-shot) dan tampilkan notifikasi informasi ringan di UI. |
| Kotak terbalik atau luas nol ($x_1 \ge x_2$ atau $y_1 \ge y_2$) | Urutkan koordinat `min/max`; jika lebar atau tinggi $= 0$, abaikan kotak tersebut atau tampilkan peringatan. |
| File bobot `.pt` tidak ditemukan saat `USE_MOCK_MODEL = False` | Munculkan pesan error informatif berisi lokasi file yang diharapkan (`weights/loca_few_shot.pt`) dan saran mengaktifkan mode Mock. |
| Memori GPU/RAM tidak mencukupi (OOM) | Tangkap error secara bersih, beri panduan *fallback* ke CPU atau model **SAFECount** (ResNet-18). |
