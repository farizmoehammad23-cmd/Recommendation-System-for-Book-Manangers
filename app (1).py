"""
Sistem Rekomendasi Buku Hybrid (SVD + TF-IDF) - Book-Crossing
Self-contained: model dilatih otomatis saat aplikasi pertama kali dibuka.

Data yang dibutuhkan (taruh di folder yang sama dengan app.py, atau upload lewat tampilan app):
    BX-Book-Ratings.csv, BX-Books.csv      (BX-Users.csv tidak diperlukan)
atau BX-CSV-Dump.zip yang berisi file-file tersebut.
"""
import csv
import glob
import io
import os
import zipfile

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

try:
    from surprise import SVD, Dataset, Reader
except Exception:  # pragma: no cover
    st.error("Paket `scikit-surprise` gagal dimuat. Pastikan ada di requirements.txt "
             "dan pilih Python 3.12/3.13 di Advanced settings saat deploy.")
    st.stop()

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_RATING_USER = 5
MIN_RATING_BUKU = 5
BEST_ALPHA = 0.3
SEED = 42

st.set_page_config(page_title="Rekomendasi Buku Hybrid", page_icon="📚", layout="wide")


# ------------------------------------------------------------- DATA LOADING
def open_source(name, uploads):
    """Cari file: upload -> csv di repo -> zip di repo. Mengembalikan file-like / path."""
    for up in uploads or []:
        if up.name.lower() == name.lower():
            return io.BytesIO(up.getvalue())
    for p in glob.glob(os.path.join(HERE, "**", name), recursive=True):
        return p
    for z in glob.glob(os.path.join(HERE, "**", "*.zip"), recursive=True):
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                if os.path.basename(member).lower() == name.lower():
                    return io.BytesIO(zf.read(member))
    return None


def data_available(uploads):
    return all(open_source(n, uploads) is not None for n in ["BX-Book-Ratings.csv", "BX-Books.csv"])


@st.cache_resource(show_spinner="Melatih model (sekitar 1-2 menit, hanya sekali)...")
def build_model(_uploads):
    rating = pd.read_csv(open_source("BX-Book-Ratings.csv", _uploads), sep=";", encoding="latin-1",
                         on_bad_lines="skip", dtype={"ISBN": str})
    buku = pd.read_csv(open_source("BX-Books.csv", _uploads), sep=";", encoding="latin-1",
                       on_bad_lines="skip", quoting=csv.QUOTE_NONE, dtype=str,
                       usecols=lambda c: c.replace('"', "") in
                       ["ISBN", "Book-Title", "Book-Author", "Publisher"])
    buku.columns = buku.columns.str.replace('"', "")
    for c in buku.columns:
        buku[c] = buku[c].str.replace('"', "", regex=False).fillna("")

    # Cleaning (sama seperti notebook)
    rating = rating.drop_duplicates(subset=["User-ID", "ISBN"], keep="last")
    rating = rating[rating["Book-Rating"] > 0]
    jumlah = rating["User-ID"].value_counts()
    rating = rating[rating["User-ID"].isin(jumlah[jumlah >= MIN_RATING_USER].index)]
    pustaka = rating.merge(buku.drop_duplicates("ISBN"), on="ISBN")
    del rating

    # Split: 2 rating terakhir tiap user disisihkan (validation & test), sisanya training
    pustaka = pustaka.sample(frac=1, random_state=SEED)
    pustaka["urutan"] = pustaka.groupby("User-ID").cumcount(ascending=False)
    train = pustaka[pustaka["urutan"] >= 2].reset_index(drop=True)

    # Tabel buku + TF-IDF (content-based)
    books = pustaka[["ISBN", "Book-Title", "Book-Author", "Publisher"]].drop_duplicates("ISBN") \
        .reset_index(drop=True)
    books.columns = ["ISBN", "Title", "Author", "Publisher"]
    tfidf = TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1, 2),
                            dtype=np.float32)
    tfidf_matrix = tfidf.fit_transform(books["Title"] + " " + books["Author"] + " " + books["Publisher"]).tocsr()
    isbn_to_row = {i: n for n, i in enumerate(books["ISBN"])}

    stats = train.groupby("ISBN")["Book-Rating"].agg(["count", "mean"])
    books["rating_count"] = books["ISBN"].map(stats["count"]).fillna(0).astype(int)
    cand_rows = np.where(books["rating_count"].values >= MIN_RATING_BUKU)[0]

    # Collaborative filtering: SVD (surprise), lalu faktor diambil agar prediksi cepat via numpy
    reader = Reader(rating_scale=(int(train["Book-Rating"].min()), 10))
    ts = Dataset.load_from_df(train[["User-ID", "ISBN", "Book-Rating"]], reader).build_full_trainset()
    svd = SVD(n_factors=100, n_epochs=30, lr_all=0.005, reg_all=0.02, random_state=SEED).fit(ts)
    cf_user_idx = {int(ts.to_raw_uid(i)): i for i in range(ts.n_users)}
    cf_item_idx = {str(ts.to_raw_iid(i)): i for i in range(ts.n_items)}
    book_to_cf = np.array([cf_item_idx.get(i, -1) for i in books["ISBN"]], dtype=np.int64)

    # Riwayat user: {user_id: (baris_buku, rating)}
    train["row"] = train["ISBN"].map(isbn_to_row)
    history = {int(u): (g["row"].values, g["Book-Rating"].values) for u, g in train.groupby("User-ID")}

    return dict(books=books, tfidf=tfidf_matrix, cand_rows=cand_rows, history=history,
                cf=dict(mu=float(ts.global_mean), bu=svd.bu, bi=svd.bi, pu=svd.pu, qi=svd.qi,
                        lo=float(ts.rating_scale[0]), hi=float(ts.rating_scale[1])),
                cf_user_idx=cf_user_idx, book_to_cf=book_to_cf)


# ----------------------------------------------------------------- SCORING
def cf_scores(M, user_id, rows):
    s = M["cf"]
    item = M["book_to_cf"][rows]
    known = item >= 0
    safe = np.where(known, item, 0)
    est = s["mu"] + np.where(known, s["bi"][safe], 0.0)
    u = M["cf_user_idx"].get(int(user_id)) if user_id is not None else None
    if u is not None:
        est = est + s["bu"][u] + np.where(known, s["qi"][safe] @ s["pu"][u], 0.0)
    return np.clip(est, s["lo"], s["hi"])


def build_profile(M, book_rows, ratings):
    w = csr_matrix((np.asarray(ratings, dtype=np.float32) / 10.0,
                    (np.zeros(len(book_rows), dtype=int), np.asarray(book_rows))),
                   shape=(1, M["tfidf"].shape[0]))
    return normalize(w @ M["tfidf"])


def recommend(M, user_id, book_rows, ratings, alpha, top_n):
    seen = set(int(b) for b in book_rows)
    rows = np.array([r for r in M["cand_rows"] if int(r) not in seen])
    cf = np.clip((cf_scores(M, user_id, rows) - 1) / 9, 0, 1)
    cb = (M["tfidf"][rows] @ build_profile(M, book_rows, ratings).T).toarray().ravel()
    score = alpha * cf + (1 - alpha) * cb
    order = np.argsort(-score)[:top_n]
    out = M["books"].iloc[rows[order]][["Title", "Author", "Publisher"]].copy()
    out["Skor CF"], out["Skor CB"], out["Skor Hybrid"] = cf[order], cb[order], score[order]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------- UI
st.title("📚 Sistem Rekomendasi Buku Hybrid")
st.caption("Collaborative Filtering (SVD) + Content-Based (TF-IDF judul, penulis, penerbit) - dataset Book-Crossing")

uploads = st.session_state.get("uploads")
if not data_available(uploads):
    st.warning("Dataset belum ditemukan di repository. Upload file di bawah ini "
               "(atau letakkan di folder yang sama dengan app.py di GitHub).")
    files = st.file_uploader("BX-Book-Ratings.csv dan BX-Books.csv", type=["csv"],
                             accept_multiple_files=True)
    if files and data_available(files):
        st.session_state["uploads"] = files
        st.rerun()
    st.stop()

M = build_model(uploads)
books = M["books"]

with st.sidebar:
    st.header("Pengaturan")
    alpha = st.slider("Alpha (0 = Content-Based, 1 = Collaborative)", 0.0, 1.0, BEST_ALPHA, 0.1,
                      help="Di notebook, alpha 0.3 memberi NDCG@10 terbaik.")
    top_n = st.slider("Jumlah rekomendasi", 5, 30, 10)
    mode = st.radio("Mode pengguna", ["Pengguna yang sudah ada", "Pengguna baru (pilih buku)"])

if mode == "Pengguna yang sudah ada":
    uid = st.selectbox("User-ID", sorted(M["history"].keys()))
    b_rows, b_rt = M["history"][int(uid)]
    liked = books.iloc[b_rows[b_rt >= 7]][["Title", "Author"]].copy()
    liked["Rating"] = b_rt[b_rt >= 7]
    st.subheader("Buku yang pernah disukai (rating >= 7)")
    st.dataframe(liked.sort_values("Rating", ascending=False).head(10), hide_index=True, width="stretch")
    if st.button("Berikan rekomendasi", type="primary"):
        st.subheader(f"Top {top_n} rekomendasi")
        st.dataframe(recommend(M, int(uid), b_rows, b_rt, alpha, top_n).round(3),
                     hide_index=True, width="stretch")
else:
    st.subheader("Pilih buku yang pernah Anda baca, lalu beri nilai")
    popular = books.sort_values("rating_count", ascending=False).head(3000)
    label = (popular["Title"] + " - " + popular["Author"]).tolist()
    label_to_row = dict(zip(label, popular.index))
    q = st.text_input("Cari judul/penulis (opsional)")
    options = [l for l in label if q.lower() in l.lower()] if q else label
    chosen = st.multiselect("Buku", options, max_selections=15)
    ratings = {l: st.slider(l, 1, 10, 8, key=f"r_{l}") for l in chosen}
    if st.button("Berikan rekomendasi", type="primary", disabled=not chosen):
        rows = np.array([label_to_row[l] for l in chosen])
        rts = np.array([ratings[l] for l in chosen])
        st.subheader(f"Top {top_n} rekomendasi")
        st.dataframe(recommend(M, None, rows, rts, alpha, top_n).round(3),
                     hide_index=True, width="stretch")
