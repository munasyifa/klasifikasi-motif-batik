# Klasifikasi Motif Batik Indonesia (CNN + Grad-CAM)

**Klasifikasi Motif Batik Indonesia Menggunakan Metode Convolutional Neural Network dan Explainable Artificial Intelligence**
Penelitian tesis Magister Sistem Informasi, Sekolah Pascasarjana, Universitas Diponegoro
Munasyifa Alfiah (NIM 30000325410018)

Website Streamlit untuk menebak 20 motif batik dari foto. Model yang dipakai adalah **ConvNeXt-Tiny**, dan **Grad-CAM** menunjukkan bagian foto yang menjadi dasar tebakannya. Hasil hanya ditampilkan jika keyakinan model minimal 0,70. Di bawah itu, website meminta foto ulang.

## Hasil utama

| | Sebelum augmentasi | Sesudah augmentasi |
|---|---|---|
| Akurasi ConvNeXt-Tiny | 98,80 ± 0,25% | **99,03 ± 0,32%** |
| F1-score makro | 98,79 ± 0,26% | **99,03 ± 0,32%** |
| Foto salah tebak (dari 3.000) | 36 | **29** |

Pengujian memakai 5-fold cross-validation (seed 42) pada 3.000 foto, 20 motif, 150 foto per motif. Selisih sebelum dan sesudah augmentasi belum signifikan secara statistik (*corrected resampled t-test*, p = 0,45).

---

## Cara memperbarui website

Streamlit Cloud memperbarui website sendiri setiap kali ada perubahan di GitHub. Yang perlu dilakukan hanya mengganti isi repository.

### 1. File yang berubah

Semua isi ZIP `batik-webapp-update.zip` harus masuk ke repository.

| Status | File atau folder | Isi |
|---|---|---|
| Ganti | `app.py` | Halaman website |
| Ganti | `requirements.txt` | TensorFlow dan OpenCV diganti ONNX Runtime yang lebih ringan |
| Ganti | `motif_info.json` | Keterangan 20 motif yang sudah diperiksa, lengkap dengan sumbernya |
| Ganti | `models/class_names.json` | Dari 18 menjadi 20 motif |
| Ganti | `.streamlit/config.toml` | Huruf website |
| Ganti | `README.md` | Dokumen ini |
| Baru | `model_batik.py` | Prediksi dan Grad-CAM |
| Baru | `grafik.py`, `tampilan.py`, `assets/gaya.css` | Grafik dan tampilan |
| Baru | `data/` | Angka hasil eksperimen (CSV) dan abstrak yang dibaca website |
| Baru | `models/convnext_tiny.onnx.part1`, `.part2`, `.part3` | Bobot ConvNeXt-Tiny, dipecah tiga |
| Baru | `models/kepala_klasifikasi.npz`, `models/model_info.json` | Lapisan akhir dan keterangan model |
| Baru | `assets/hasil/` (`gradcam/`, `salah/`, 2 gambar contoh) | Gambar hasil terbaru |
| Baru | `assets/motif/batik_betawi.jpg`, `batik_buketan.jpg` | Foto dua motif baru |

**Hapus** file lama ini karena sudah tidak dipakai:

```
models/model_batik_final.weights.h5
assets/hasil/akurasi_loss_uji.png
assets/hasil/augmentasi_srikaton.jpg
assets/hasil/confusion_matrix_final.png
assets/hasil/confusion_matrix_sebelum_sesudah.png
assets/hasil/distribusi_data.png
assets/hasil/f1_per_kelas.png
assets/hasil/gradcam_contoh.jpg
assets/hasil/gradcam_salah_klasifikasi.jpg
assets/hasil/kurva_pelatihan.png
assets/hasil/prf_per_kelas.png
```

Jika versi ZIP sebelumnya sudah terlanjur diunggah, hapus juga `data/evaluasi_xai.csv`. Langkah lainnya sama.

**Jangan dihapus:** 18 foto lama di `assets/motif/` dan `assets/logo_undip.png`. Keduanya masih dipakai dan tidak ada di ZIP karena tidak berubah.

### 2. Kirim ke GitHub (pilih satu cara)

#### Cara A: Git di terminal

```bash
cd batik-webapp            # folder repository, yang berisi app.py
git pull

# Ekstrak ZIP, lalu salin isi folder batik-webapp dari ZIP ke folder ini (pilih "Replace").
# Setelah itu hapus file lama:
git rm --ignore-unmatch models/model_batik_final.weights.h5
git rm --ignore-unmatch assets/hasil/*.png assets/hasil/augmentasi_srikaton.jpg assets/hasil/gradcam_contoh.jpg assets/hasil/gradcam_salah_klasifikasi.jpg

git add -A
git status                 # periksa daftar perubahan
git commit -m "Perbarui website: ConvNeXt-Tiny, 20 motif, sebelum dan sesudah augmentasi"
git push
```

#### Cara B: GitHub Desktop

1. Buka repository, lalu klik **Fetch origin** atau **Pull origin**.
2. Klik **Repository > Show in Explorer**.
3. Salin isi folder `batik-webapp` dari ZIP ke sana, pilih **Replace**. Hapus file lama pada daftar di atas.
4. Kembali ke GitHub Desktop, isi *Summary*, klik **Commit to main**, lalu **Push origin**.

#### Cara C: lewat situs GitHub

1. Buka repository, masuk ke folder tempat `app.py` berada.
2. Klik **Add file > Upload files**. Seret semua isi folder `batik-webapp` dari ZIP, termasuk folder `.streamlit`.
3. Klik **Commit changes** dan tunggu sampai selesai. Total unggahan sekitar 56 MB.
4. Hapus file lama satu per satu: buka filenya, klik **⋯ > Delete file**.

Semua file di ZIP berukuran di bawah 25 MB, sehingga cara C juga bisa dipakai.

### 3. Periksa website

1. Buka [share.streamlit.io](https://share.streamlit.io) dan lihat log aplikasi. Pemasangan paket baru biasanya butuh beberapa menit.
2. Jika tampilan belum berubah, klik **⋮ > Reboot app**, lalu muat ulang browser dengan **Ctrl + F5**.
3. Pastikan halaman depan menampilkan **99,03%** dan **20 motif**, lalu coba unggah satu foto.

### Jika ada masalah

| Pesan | Penyebab dan solusi |
|---|---|
| `File models/convnext_tiny.onnx.partN belum ada` | Salah satu dari tiga bagian bobot belum terunggah. |
| `File bobot tidak utuh` | Unggahan terputus. Unggah ulang ketiga file `.part`. |
| `ModuleNotFoundError: onnxruntime` | `requirements.txt` masih versi lama. Ganti, lalu Reboot app. |
| `No module named 'grafik'` atau `'tampilan'` | File `.py` baru tidak berada satu folder dengan `app.py`. |
| Halaman lama masih muncul | Pastikan push masuk ke branch yang dipakai Streamlit (biasanya `main`). |

---

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

## Struktur folder

```
batik-webapp/
├── app.py                 halaman website
├── model_batik.py         prediksi dan Grad-CAM
├── grafik.py              grafik hasil penelitian
├── tampilan.py            pola batik, foto motif, logo
├── motif_info.json        asal dan arti tiap motif (boleh disunting)
├── requirements.txt
├── data/                  angka hasil eksperimen (CSV)
├── models/                bobot ConvNeXt-Tiny dan daftar motif
├── assets/
│   ├── gaya.css           warna, ukuran huruf, jarak
│   ├── logo_undip.png
│   ├── motif/             satu foto contoh per motif
│   └── hasil/             contoh augmentasi dan Grad-CAM
└── .streamlit/config.toml
```

## Catatan model

- Bobot berasal dari `batik_ConvNeXt-Tiny.onnx` (seed 42, fold 4, akurasi uji fold tersebut 98,84%).
- File aslinya 106 MB, melebihi batas GitHub 100 MB per file. Karena itu bobot disimpan dalam presisi 16-bit (53 MB) dan dipecah tiga. `model_batik.py` menyatukannya saat website mulai.
- Praproses dan test-time augmentation sama dengan `predict_batik.py`. Pada 18 foto contoh, selisih probabilitas dengan model PyTorch asli paling besar 0,0001.

## Mengubah isi

- **Keterangan motif:** sunting `motif_info.json`. Isian `sumber` hanya catatan dan tidak tampil di website.
- **Abstrak:** sunting `data/abstrak_id.md` dan `data/abstrak_en.md`.
- **Ambang keyakinan:** ubah `AMBANG = 0.70` di `app.py`.
- **Angka hasil:** ganti CSV di `data/` dengan nama dan kolom yang sama. Kartu angka dan grafik ikut berubah, tetapi beberapa kalimat penjelasan di `app.py` memuat angka langsung dan perlu disunting.

Sistem ini adalah prototipe penelitian dan bukan pengganti penilaian ahli batik.
