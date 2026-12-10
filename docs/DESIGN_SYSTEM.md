# DESIGN_SYSTEM.md — UI/UX & Ergonomi Gradio FloraDensity

> **Tier 2 Context:** Panduan visual, tata letak antarmuka Gradio, token desain, dan *visual states*. Untuk alur logika penghitungan dan rendering *overlay*, lihat `docs/specs/02-interactive-plant-counter.md`.

## 1. Prinsip Desain
* **Estetika:** Bersih, modern, bergaya *scientific dashboard*.
* **Optimasi Presentasi:** Dirancang agar rapi dan terbaca jelas untuk tangkapan layar laporan akademis serta video demo LinkedIn berdurasi 30–60 detik.
* **Responsivitas:** *Desktop-First* dengan tata letak 2 kolom yang beradaptasi secara rapi pada layar lebih kecil.

## 2. Design Tokens
* **Warna Aksen Utama (Primary CTA):** Hijau Botani `#16A34A` — digunakan pada tombol utama **"Hitung Objek"** dan elemen penekanan (*highlight*) metrik utama.
* **Badge Referensi:** Label ringkas bergaya pil/tag bertuliskan `CVPR 2026 Oral — TPC-268`.
* **Hierarki Metrik (KPI Card):** Tipografi angka besar dan kontras tinggi untuk menampilkan estimasi jumlah objek (angka bulat utama + nilai desimal mentah sebagai subteks).
* **Skala Warna Heatmap:** Menggunakan *colormap* kontras tinggi (`JET` atau `TURBO`) yang dilengkapi *colorbar* kepadatan (detail blending di `docs/specs/02-interactive-plant-counter.md`).

## 3. Struktur Layout 2 Kolom (Gradio)

### Header
* Judul aplikasi: **FloraDensity**
* *Badge* referensi: `CVPR 2026 Oral — TPC-268`
* Ringkasan cara pakai 1 kalimat (unggah foto/pilih sampel -> tandai 1–3 kotak contoh -> klik Hitung Objek).

### Kolom Kiri — Input & Kontrol
1. **Kanvas Gambar Interaktif:** Area unggah foto sekaligus tempat menggambar **1 hingga 3 kotak contoh (*exemplar*)** pada organ tanaman target.
2. **Baris Preset Examples:** 3–4 foto sampel siap klik agar dosen/penguji dapat langsung menguji sistem tanpa perlu mencari gambar sendiri.
3. **Kontrol Parameter:**
   * Slider **Opacity Heatmap**: rentang `0.0` hingga `1.0` (nilai bawaan/default: `0.5`).
   * Toggle/Tombol **Mode Demo / Inference** (menampilkan/mengendalikan status mode Mock vs model asli bila tersedia).
4. **Tombol Aksi Utama:** **"Hitung Objek"** dengan warna kontras `#16A34A`.

### Kolom Kanan — Output & Analitik
1. **Kartu Metrik Besar (KPI Card):** Menampilkan total objek terdeteksi (dibulatkan & desimal mentah), disertai info ringkas **Waktu Inferensi (detik)** dan **Status Perangkat** (`CPU` / `CUDA`).
2. **Visualisasi Hasil:** Gambar dengan *density map overlay* + *colorbar* kepadatan, ditampilkan berdampingan (*side-by-side*) dengan gambar asli.
3. **Tab / Accordion Ringkasan Benchmark:** Menampilkan tabel ringkas performa evaluasi ($\text{MAE}$, $\text{RMSE}$, $R^2$) pada subset TPC-268 secara langsung di dalam aplikasi (sumber metrik: `docs/specs/03-benchmark-and-error-analysis.md`).

## 4. Aturan Visual State (Ergonomi & Umpan Balik)
* **Idle / Awal:** Kanvas menampilkan instruksi singkat dan baris *Preset Examples* yang langsung dapat diklik.
* **Loading / Processing:** Menampilkan indikator progres Gradio saat *preprocessing* dan inferensi berjalan agar pengguna tahu sistem sedang memproses.
* **Warning / Validasi Gagal:** Jika pengguna menekan **"Hitung Objek"** tanpa menggambar kotak *exemplar* (atau belum mengunggah gambar), tampilkan pesan peringatan yang jelas di UI (mis. `gr.Warning` / kotak pesan status) tanpa membuat aplikasi *crash* (lihat daftar *edge cases* di `docs/specs/04-model-contracts-and-validation.md`).
* **Success / Hasil:** Memperbarui KPI Card, menampilkan visualisasi *overlay* + *colorbar*, serta memperbarui metadata waktu inferensi dan perangkat.
