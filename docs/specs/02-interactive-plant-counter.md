# Spec 02: Interactive Plant Counter, Density Integral & Heatmap Overlay

> **Tier 2 Context (Vertical Slice):** Sumber kebenaran tunggal (*SSOT*) untuk alur interaksi pengguna 6 langkah, rumus integral *density map*, dan logika rendering visualisasi *overlay heatmap*. Modul pemilik: `app.py` dan `src/visualize.py`.

---

## 1. Alur Pengguna 6 Langkah (End-to-End UI Flow)
1. **Pemilihan Sumber Gambar:** Pengguna membuka aplikasi web **FloraDensity** dan mengunggah foto sendiri **atau** memilih gambar dari baris *Preset Examples* (galeri sampel TPC-268).
2. **Anotasi Exemplar:** Pengguna menggambar **1 hingga 3 kotak contoh (*exemplar bounding boxes*)** di sekitar organ tanaman target (misalnya buah atau bunga) pada kanvas interaktif.
3. **Konfigurasi Opsional:** Pengguna mengatur slider *Opacity Heatmap* (`0.0 - 1.0`, default `0.5`) dan tombol *Mode Demo/Inference*.
4. **Pemicu Inferensi:** Pengguna menekan tombol **"Hitung Objek"**.
5. **Pipeline Pemrosesan:** Sistem memvalidasi input (lihat `docs/specs/04-model-contracts-and-validation.md`) $\rightarrow$ *preprocessing* (*resize* + normalisasi + penskalaan koordinat sesuai `docs/specs/01-tpc268-data-and-schema.md`) $\rightarrow$ inferensi model $\rightarrow$ integral *density map* $\rightarrow$ pembuatan *colormap overlay*.
6. **Penyajian Output:** Sistem menampilkan:
   * **Angka Estimasi Jumlah Objek** (nilai dibulatkan dan nilai desimal mentah).
   * **Gambar Hasil Overlay *Density Map*** berdampingan dengan gambar asli (+ *colorbar*).
   * **Waktu Inferensi (detik)** dan status perangkat aktif (`CPU` / `CUDA`).

---

## 2. Rumus Integral Density Map (SSOT)
Total estimasi jumlah objek $\hat{y}$ wajib dihitung dari integral/penjumlahan seluruh elemen pada matriks *density map* $D$:

$$
\hat{y} = \sum_{x, y} D(x, y)
$$

* **Format Tampilan:** Tampilkan nilai bulat `round(pred_count)` sebagai angka utama KPI Card dan nilai mentah desimal (mis. `42.37`) sebagai keterangan presisi.

---

## 3. Logika Visualisasi Overlay (`src/visualize.py`)
1. **Penyelarasan Ukuran:** *Resize* matriks *density map* $D$ agar sama dengan dimensi spasial citra tampilan (catatan: total estimasi $\hat{y}$ **harus dihitung sebelum** *resize* untuk visualisasi agar nilai integral tidak berubah).
2. **Normalisasi Visual:** Skalakan nilai *density map* ke rentang $[0, 255]$ (`uint8`) secara aman (hindari pembagian nol bila $\max(D) = 0$).
3. **Penerapan Colormap:** Terapkan *colormap* OpenCV **`JET`** atau **`TURBO`** pada peta kepadatan ter-normalisasi.
4. **Alpha Blending:** Gabungkan citra asli $I$ dan *heatmap* $H$ berdasarkan parameter slider transparansi $\alpha \in [0.0, 1.0]$:

   $$
   I_{\text{overlay}} = (1 - \alpha) \cdot I + \alpha \cdot H
   $$

5. **Elemen Pendukung:** Gambar kotak *exemplar* (opsional/terlihat jelas) dan sertakan *colorbar* skala kepadatan agar interpretasi visual mudah dipahami saat presentasi.

*Referensi Silang:* Untuk tata letak 2 kolom, warna aksen `#16A34A`, dan *visual states* Gradio, lihat `docs/DESIGN_SYSTEM.md`.
