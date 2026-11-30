# Sistem Rekomendasi Buku Hybrid (Streamlit)

Collaborative Filtering (SVD) + Content-Based (TF-IDF) pada dataset Book-Crossing.

## Isi folder

```
streamlit_app/
├── app.py                  # aplikasi Streamlit
├── prepare_artifacts.py    # dijalankan SEKALI untuk membuat folder artifacts/
├── requirements.txt        # dependensi untuk deploy (tanpa scikit-surprise)
├── .gitignore
└── artifacts/              # hasil prepare_artifacts.py (WAJIB ikut di-commit)
```

## Langkah 1 – Buat artefak model (sekali saja, di Colab atau laptop)

Di Colab (cara termudah, karena scikit-surprise sudah terbukti jalan di notebook Anda):

```python
!pip install pandas numpy scipy scikit-learn scikit-surprise
# upload prepare_artifacts.py + 3 file CSV ke /content, lalu:
!python prepare_artifacts.py --users BX-Users.csv --ratings BX-Book-Ratings.csv --books BX-Books.csv --out artifacts
!zip -r artifacts.zip artifacts      # lalu download artifacts.zip dan ekstrak ke folder proyek
```

Folder `artifacts/` berisi: `svd.npz`, `tfidf.npz`, `books.csv.gz`, `interactions.npz`, `config.json`.
Dataset mentah dan scikit-surprise **tidak** dibutuhkan saat deploy.

## Langkah 2 – Tes lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Langkah 3 – Deploy ke Streamlit Community Cloud (gratis)

1. Buat repository GitHub baru, lalu push isi folder ini (termasuk `artifacts/`).
   ```bash
   git init && git add . && git commit -m "hybrid recsys"
   git branch -M main
   git remote add origin https://github.com/<username>/<repo>.git
   git push -u origin main
   ```
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app**.
3. Pilih repository, branch `main`, Main file path `app.py`, lalu **Deploy**.
4. Pilih Python 3.11 atau 3.12 di *Advanced settings* bila diminta.

Batas ukuran file GitHub adalah 100 MB per file; jika `tfidf.npz` melebihi itu, kecilkan
`max_features` di `prepare_artifacts.py` (mis. 15000) atau pakai Git LFS.

## Catatan penting

- Pengelompokan popularitas di `prepare_artifacts.py` memakai **ISBN**. Di notebook versi terakhir
  `groupby('Book-Title')` dipakai, sehingga `all_books` (yang dicocokkan ke ISBN) akan kosong dan
  evaluasi/rekomendasi gagal; output notebook Anda berasal dari versi sebelumnya yang memakai ISBN.
- Mode "pengguna baru": bagian CF memakai bias buku (karena user tidak ada di model), bagian CB memakai
  buku yang dipilih.
