# BG Remover Pro — Aplikasi Windows `.exe` Hapus Background Akurat (PNG Transparan + Metadata Utuh)

Aplikasi desktop Windows (`.exe`) untuk menghapus background gambar (terutama **JPG/JPEG**) dengan akurasi sangat tinggi menggunakan model AI **BRIA RMBG 2.0**, **BiRefNet**, & **IS-Net**, menghasilkan **PNG transparan** sambil **mempertahankan seluruh metadata asli tanpa diubah**.

---

## Fitur Utama

1. **Akurasi Potongan Sangat Tinggi (State-of-the-Art AI + Edge Refinement)**
   - **BRIA RMBG 2.0** *(default / rekomendasi)* — model SOTA terbaru dengan tepi sangat tajam dan paling tahan memakan area gelap/bayangan pada objek (~977 MB).
   - **BiRefNet General** — akurat untuk objek umum, produk, rambut & detail rumit (~973 MB).
   - **BiRefNet Dynamic** — varian multi-skala untuk foto portrait/landscape rasio non-persegi (~927 MB).
   - **BiRefNet Portrait** — dioptimalkan khusus untuk foto orang & helai rambut halus (~973 MB).
   - **BiRefNet Lite** — lebih cepat di CPU dengan ketajaman tetap tinggi (~224 MB).
   - **IS-Net General** — ringan dan cepat untuk PC dengan RAM terbatas (~178 MB).
   - **Color Guided Filter (Pertajam Tepi)** — menyelaraskan alpha mask resolusi 1024×1024 tepat ke tepi piksel RGB asli beresolusi tinggi sehingga pinggir subjek tidak melenceng atau kemakan.
   - **Geser Pinggir Mask (`-3.0` s/d `+3.0 px`)** — perluas (`+`) atau kikis (`-`) batas mask secara halus tanpa blur/feather.
   - **Color Decontamination (Hapus Halo Pinggir)** — menghilangkan bias warna latar di tepi semi-transparan secara terlokalisasi tanpa merusak detail tipis.

2. **Konversi JPG → PNG Transparan Tanpa Merubah Metadata**
   - **EXIF** disalin 100% utuh ke chunk `eXIf` PNG (kamera, lensa, tanggal pengambilan/`DateTimeOriginal`, GPS, copyright, MakerNote, Orientation — **identik byte-per-byte**).
   - **EXIF Orientation Aman**: AI tetap memproses gambar dalam posisi tegak agar akurasi maksimal, lalu menyelaraskan hasil alpha mask kembali ke grid piksel asli sehingga tag `Orientation` di EXIF tidak perlu diubah.
   - **XMP** disalin ke chunk standar Adobe `XML:com.adobe.xmp` (`iTXt`).
   - **ICC Color Profile** (`iCCP`), **DPI** (`pHYs`), **JPEG Comment**, dan **Photoshop/IPTC (`APP13` / `8BIM`)** ikut dipertahankan.
   - **Tanggal file asli (`mtime`/`atime`)** dapat dipertahankan secara opsional.
   - Dilengkapi tab **Verifikasi Metadata** langsung di dalam aplikasi untuk membandingkan metadata JPG sumber vs PNG hasil secara real-time.

3. **Antarmuka Windows Modern & Praktis**
   - Mendukung **Drag & Drop** langsung dari Windows Explorer (file tunggal, banyak file, atau folder batch).
   - Preview **Sebelum & Sesudah** dengan latar kotak-kotak transparan (checkerboard).
   - Model AI diunduh otomatis satu kali saat pertama dipakai (dan bisa juga import file `.onnx` manual untuk penggunaan 100% offline).

---

## Cara Otomatis Jadi `.exe` Lewat GitHub Actions (Tanpa Perlu Windows!)

Proyek ini sudah dilengkapi workflow otomatis di `.github/workflows/build-windows-exe.yml`. Setiap kali kode di-push ke GitHub, server Windows milik GitHub akan otomatis menjalankan unit test dan mem-build **`BGRemoverPro.exe`**.

### Langkah-langkah:

1. **Buat Repository Baru di GitHub**
   - Buka [github.com/new](https://github.com/new), beri nama misalnya `bg-remover-pro`, lalu klik **Create repository**.

2. **Upload / Push Proyek Ini ke GitHub**
   Jalankan perintah berikut di terminal (dari dalam folder proyek `bg-remover-pro`):
   ```bash
   git init
   git add .
   git commit -m "Initial commit: BG Remover Pro"
   git branch -M main
   git remote add origin https://github.com/USERNAME_ANDA/bg-remover-pro.git
   git push -u origin main
   ```

3. **Download File `.exe` dari GitHub Actions**
   - Buka repository Anda di GitHub → klik tab **Actions**.
   - Klik workflow **Build Windows EXE** yang sedang/selesai berjalan (tunggu ±3–5 menit hingga centang hijau).
   - Scroll ke bagian **Artifacts** di bawah → klik **`BGRemoverPro-Windows-x64-cpu`** untuk mengunduh file ZIP berisi **`BGRemoverPro.exe`**.

4. *(Opsional)* **Buat GitHub Release Otomatis**
   Jika ingin file `.exe` muncul rapi di halaman **Releases**:
   ```bash
   git tag v1.0.0
   git push origin v1.0.0
   ```
   File `BGRemoverPro.exe` dan `SHA256SUMS.txt` akan otomatis dilampirkan di tab **Releases**!

5. *(Opsional)* **Build Versi GPU Windows (DirectML)**
   Di tab **Actions** → pilih **Build Windows EXE** → klik **Run workflow** → pilih `accelerator: directml` → klik **Run workflow**.

---

## Catatan Penggunaan Pertama di Windows

- Saat pertama kali klik **Hapus Background**, aplikasi akan otomatis mengunduh model AI pilihan Anda (misalnya BRIA RMBG 2.0 ~977 MB atau BiRefNet Lite ~224 MB) ke `%LOCALAPPDATA%\BGRemoverPro\models`. Setelah itu aplikasi bisa berjalan **100% offline**.
- Untuk mode **portable** (misalnya di flashdisk), buat folder bernama `models` di sebelah `BGRemoverPro.exe` dan letakkan file `.onnx` di dalamnya.
- Karena `.exe` hasil build sendiri belum memiliki sertifikat digital berbayar (code signing), Windows SmartScreen mungkin menampilkan peringatan pertama kali — cukup klik **More info → Run anyway**.

---

## Mode Command Line (Opsional)

Selain GUI, aplikasi juga mendukung CLI:
```bash
python main.py --cli foto.jpg -o hasil.png -m bria-rmbg-2.0 --mask-offset 0.5
```
