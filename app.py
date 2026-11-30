"""
Sistem Rekomendasi Buku - Hybrid (Collaborative Filtering SVD + Content-Based TF-IDF)
Jalankan lokal:  streamlit run app.py
Artefak model dibuat oleh prepare_artifacts.py dan dibaca dari folder ./artifacts
"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz
from sklearn.preprocessing import normalize

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")

st.set_page_config(page_title="Rekomendasi Buku Hybrid", page_icon="📚", layout="wide")


# ------------------------------------------------------------------ LOADERS
@st.cache_resource(show_spinner="Memuat model...")
def load_all():
    if not os.path.exists(os.path.join(ART, "svd.npz")):
        return None
    svd = np.load(os.path.join(ART, "svd.npz"), allow_pickle=False)
    books = pd.read_csv(os.path.join(ART, "books.csv.gz"), dtype={"ISBN": str})
    for c in ["Title", "Author", "Publisher"]:
        books[c] = books[c].fillna("")
    tfidf = load_npz(os.path.join(ART, "tfidf.npz")).tocsr()
    inter = np.load(os.path.join(ART, "interactions.npz"), allow_pickle=False)
    with open(os.path.join(ART, "config.json")) as f:
        cfg = json.load(f)

    # Pemetaan id
    cf_user_idx = {int(u): i for i, u in enumerate(svd["users"])}
    cf_item_idx = {str(i): n for n, i in enumerate(svd["items"])}
    isbn_to_row = {isbn: i for i, isbn in enumerate(books["ISBN"])}

    # Skor CF per baris buku: indeks item SVD (-1 bila tidak ada di model)
    book_to_cf = np.array([cf_item_idx.get(i, -1) for i in books["ISBN"]], dtype=np.int64)

    # Riwayat training per user: {user_id: (book_rows, ratings)}
    df = pd.DataFrame({"u": inter["user_id"], "b": inter["book_idx"], "r": inter["rating"]})
    history = {int(u): (g["b"].values, g["r"].values) for u, g in df.groupby("u")}

    # Kandidat rekomendasi: buku yang cukup dikenal (sama seperti notebook)
    cand_rows = np.where(books["rating_count"].values >= cfg["min_rating_buku"])[0]

    return dict(svd=svd, books=books, tfidf=tfidf, cfg=cfg, cf_user_idx=cf_user_idx,
                book_to_cf=book_to_cf, history=history, cand_rows=cand_rows,
                isbn_to_row=isbn_to_row)


# ---------------------------------------------------------------- SCORING
def cf_scores(M, user_id, rows):
    """Prediksi rating SVD (skala 1-10), meniru surprise.SVD.predict."""
    s = M["svd"]
    mu = float(s["mu"])
    item_idx = M["book_to_cf"][rows]
    known_item = item_idx >= 0
    safe = np.where(known_item, item_idx, 0)

    est = np.full(len(rows), mu, dtype=np.float64)
    bi = np.where(known_item, s["bi"][safe], 0.0)
    est += bi
    u = M["cf_user_idx"].get(int(user_id)) if user_id is not None else None
    if u is not None:
        est += s["bu"][u]
        est += np.where(known_item, s["qi"][safe] @ s["pu"][u], 0.0)
    return np.clip(est, float(s["min_rating"]), float(s["max_rating"]))


def build_profile(M, book_rows, ratings):
    from scipy.sparse import csr_matrix
    w = csr_matrix((np.asarray(ratings, dtype=np.float32) / 10.0,
                    (np.zeros(len(book_rows), dtype=int), np.asarray(book_rows))),
                   shape=(1, M["tfidf"].shape[0]))
    return normalize(w @ M["tfidf"])


def cb_scores(M, profile, rows):
    return (M["tfidf"][rows] @ profile.T).toarray().ravel()


def recommend(M, user_id, book_rows, ratings, alpha, top_n):
    seen = set(int(b) for b in book_rows)
    rows = np.array([r for r in M["cand_rows"] if int(r) not in seen])
    cf = cf_scores(M, user_id, rows)
    cb = cb_scores(M, build_profile(M, book_rows, ratings), rows)
    cf01 = np.clip((cf - 1) / 9, 0, 1)
    score = alpha * cf01 + (1 - alpha) * cb
    order = np.argsort(-score)[:top_n]
    out = M["books"].iloc[rows[order]][["ISBN", "Title", "Author", "Publisher"]].copy()
    out["Skor CF"] = cf01[order]
    out["Skor CB"] = cb[order]
    out["Skor Hybrid"] = score[order]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------- UI
st.title("📚 Sistem Rekomendasi Buku Hybrid")
st.caption("Menggabungkan Collaborative Filtering (SVD) dan Content-Based (TF-IDF judul, penulis, penerbit) "
           "pada dataset Book-Crossing.")

M = load_all()
if M is None:
    st.error("Folder `artifacts/` belum ada. Jalankan `python prepare_artifacts.py` terlebih dahulu "
             "(lihat README.md), lalu commit folder `artifacts/` ke repository.")
    st.stop()

books, cfg = M["books"], M["cfg"]

with st.sidebar:
    st.header("Pengaturan")
    alpha = st.slider("Alpha (0 = Content-Based, 1 = Collaborative)", 0.0, 1.0,
                      float(cfg["best_alpha"]), 0.1,
                      help="Hasil optimasi di notebook: alpha 0.3 memberi NDCG@10 terbaik.")
    top_n = st.slider("Jumlah rekomendasi", 5, 30, int(cfg["k"]))
    mode = st.radio("Mode pengguna", ["Pengguna yang sudah ada", "Pengguna baru (pilih buku)"])
    st.markdown(f"**Alpha:** {alpha:.1f} · **Beta:** {1 - alpha:.1f}")

if mode == "Pengguna yang sudah ada":
    user_ids = sorted(M["history"].keys())
    c1, c2 = st.columns([1, 3])
    with c1:
        uid = st.selectbox("User-ID", user_ids, index=0)
    b_rows, b_ratings = M["history"][int(uid)]
    liked = books.iloc[b_rows[b_ratings >= 7]][["Title", "Author"]].copy()
    liked["Rating"] = b_ratings[b_ratings >= 7]
    with c2:
        st.subheader("Buku yang pernah disukai (rating ≥ 7)")
        st.dataframe(liked.sort_values("Rating", ascending=False).head(10), hide_index=True,
                     width="stretch")
    if st.button("Berikan rekomendasi", type="primary"):
        rec = recommend(M, int(uid), b_rows, b_ratings, alpha, top_n)
        st.subheader(f"Top {top_n} rekomendasi")
        st.dataframe(rec.drop(columns=["ISBN"]).round(3), hide_index=True, width="stretch")
else:
    st.subheader("Pilih buku yang pernah Anda baca dan beri nilai")
    st.caption("Untuk pengguna baru, bagian Collaborative Filtering hanya memakai popularitas/bias buku; "
               "bagian Content-Based memakai profil dari buku yang Anda pilih.")
    popular = books.sort_values("rating_count", ascending=False).head(3000)
    label = (popular["Title"] + " — " + popular["Author"]).tolist()
    label_to_row = dict(zip(label, popular.index))
    q = st.text_input("Cari judul/penulis (opsional)")
    options = [l for l in label if q.lower() in l.lower()] if q else label
    chosen = st.multiselect("Buku", options, max_selections=15)
    ratings = {}
    for l in chosen:
        ratings[l] = st.slider(l, 1, 10, 8, key=f"r_{l}")
    if st.button("Berikan rekomendasi", type="primary", disabled=not chosen):
        rows = np.array([label_to_row[l] for l in chosen])
        rts = np.array([ratings[l] for l in chosen])
        rec = recommend(M, None, rows, rts, alpha, top_n)
        st.subheader(f"Top {top_n} rekomendasi")
        st.dataframe(rec.drop(columns=["ISBN"]).round(3), hide_index=True, width="stretch")

with st.expander("Tentang model"):
    st.markdown(
        "- **CF**: SVD (100 faktor, 30 epoch) dilatih pada rating ≥ 1, skala 1–10 dinormalisasi ke 0–1.\n"
        "- **CB**: TF-IDF (1–2 gram, 30.000 fitur) dari judul + penulis + penerbit; profil user = "
        "rata-rata terbobot rating/10, kemiripan dengan cosine.\n"
        "- **Hybrid**: `alpha × skor_CF + (1 − alpha) × skor_CB`.\n"
        "- Hasil evaluasi di notebook (test, 1 positif vs 100 acak): Recall@10 Hybrid ≈ 0.41, "
        "CB ≈ 0.39, CF ≈ 0.18, Random ≈ 0.10.")
