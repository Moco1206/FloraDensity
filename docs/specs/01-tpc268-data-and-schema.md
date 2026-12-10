# Spec 01: TPC-268 Data Adapter, Coordinate Scaling & Output Schema

> **Tier 2 Context (Vertical Slice):** Sumber kebenaran tunggal (*SSOT*) untuk skema data anotasi TPC-268, konversi poligon ke *bounding box*, rumus penskalaan koordinat saat *resize*, serta skema tabel hasil evaluasi CSV. Modul pemilik: `src/dataset.py`.

---

## 1. Skema Anotasi Input (`tpc268_annotations.json`)
Adapter membaca file anotasi resmi dari repositori `tiny-smart/TPC-268` dengan struktur per nama file gambar sebagai berikut:

```json
{
  "image_filename.jpg": {
    "species": "Zea mays",
    "organ": "fruit",
    "points": [[120.5, 340.2], [185.0, 410.8]],
    "box_examples_coordinates": [
      [[100, 320], [140, 320], [140, 360], [100, 360]]
    ]
  }
}
```

* **`species` (`string`):** Nama ilmiah spesies berdasarkan taksonomi TPC-268.
* **`organ` (`string`):** Kategori organ tanaman (`fruit`, `flower`, `leaf`, dll.).
* **`points` (`list[[x, y]]`):** Koordinat titik *ground truth* setiap objek; panjang array (`len(points)`) adalah *ground truth count* $y_i$.
* **`box_examples_coordinates` (`list[polygon]`):** Daftar kotak *exemplar* (masing-masing berupa poligon 4 titik sudut `[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]`).

> **Catatan Subset Manifest (`data/subset_manifest.json`):** Berisi daftar nama file gambar uji terpilih sesuai kebijakan *Subset-First* (5–10 gambar mini-sampel untuk lokal; 100–200 gambar dari 5–10 kategori buah/bunga untuk benchmark Colab).

---

## 2. Konversi Poligon 4 Titik ke Bounding Box Standar
Sebelum masuk ke lapisan *RoI Align* pada model, setiap poligon 4 titik `P = [(x_1, y_1), (x_2, y_2), (x_3, y_3), (x_4, y_4)]` wajib dikonversi menjadi format $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$:

$$
x_{\min} = \min_{k} x_k, \quad y_{\min} = \min_{k} y_k, \quad x_{\max} = \max_{k} x_k, \quad y_{\max} = \max_{k} y_k
$$

---

## 3. Rumus Penskalaan Koordinat Saat Resize
Setiap kali citra asli berukuran $(W_{\text{orig}}, H_{\text{orig}})$ di-*resize* menjadi $(W_{\text{new}}, H_{\text{new}})$, koordinat kotak *exemplar* $[x_1, y_1, x_2, y_2]$ **wajib diskalakan secara proporsional** dengan rasio skala $(s_x, s_y)$:

$$
s_x = \frac{W_{\text{new}}}{W_{\text{orig}}}, \qquad s_y = \frac{H_{\text{new}}}{H_{\text{orig}}}
$$

$$
[x_1', y_1', x_2', y_2'] = [x_1 \cdot s_x,\; y_1 \cdot s_y,\; x_2 \cdot s_x,\; y_2 \cdot s_y]
$$

*Verifikasi Wajib (Fase 1):* Visualisasikan kotak ter-skala di atas gambar hasil *resize* pada 1 gambar sampel untuk memastikan kotak tetap menempel tepat pada objek target.

---

## 4. Skema Tabel Output Evaluasi (`outputs/benchmark_results.csv`)
| Kolom | Tipe Data | Deskripsi |
| :--- | :--- | :--- |
| `image_id` | `string` | Nama file gambar uji |
| `species` | `string` | Nama ilmiah spesies (dari taksonomi TPC-268) |
| `organ` | `string` | Jenis organ tanaman (`fruit`, `flower`, `leaf`, dll.) |
| `gt_count` | `int` | Jumlah asli objek (panjang array `points`) |
| `pred_count` | `float` | Total penjumlahan *density map* prediksi ($\hat{y}_i$) |
| `abs_error` | `float` | $|y_i - \hat{y}_i|$ |
| `sq_error` | `float` | $(y_i - \hat{y}_i)^2$ |
| `inference_ms` | `float` | Durasi inferensi dalam milidetik |

*Referensi Silang:* Untuk konversi ke tensor PyTorch & normalisasi ImageNet, lihat `docs/specs/04-model-contracts-and-validation.md`. Untuk rumus agregasi metrik dari CSV ini, lihat `docs/specs/03-benchmark-and-error-analysis.md`.
