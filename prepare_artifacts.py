"""
prepare_artifacts.py
--------------------
Jalankan SEKALI (di Colab / laptop) untuk mengubah pipeline notebook menjadi
file artefak kecil di folder `artifacts/`. Aplikasi Streamlit (app.py) hanya
membaca folder tersebut, jadi tidak perlu dataset mentah (~100 MB) maupun
scikit-surprise saat deploy.

Pemakaian:
    pip install pandas numpy scipy scikit-learn scikit-surprise
    python prepare_artifacts.py --users BX-Users.csv \
                                --ratings BX-Book-Ratings.csv \
                                --books BX-Books.csv \
                                --out artifacts
"""
import argparse
import csv
import json
import os
import random

import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from surprise import SVD, Dataset, Reader

# --- Parameter yang sama dengan notebook ---------------------------------
HAPUS_RATING_0 = True
MIN_RATING_USER = 5
MIN_RATING_BUKU = 5
BEST_ALPHA = 0.3   # hasil optimasi alpha di notebook (NDCG@10 tertinggi)
K = 10
SEED = 42


def main(args):
    random.seed(SEED)
    np.random.seed(SEED)
    os.makedirs(args.out, exist_ok=True)

    # ------------------------------------------------------------ LOAD DATA
    user = pd.read_csv(args.users, sep=";", encoding="latin-1", on_bad_lines="skip")
    rating = pd.read_csv(args.ratings, sep=";", encoding="latin-1", on_bad_lines="skip")
    buku = pd.read_csv(args.books, sep=";", encoding="latin-1", on_bad_lines="skip",
                       quoting=csv.QUOTE_NONE)

    buku.columns = buku.columns.str.replace('"', "")
    for col in buku.columns:
        if pd.api.types.is_string_dtype(buku[col]):
            buku[col] = buku[col].str.replace('"', "")

    pustaka = rating.merge(buku, on="ISBN").merge(user, on="User-ID")
    print("Ukuran pustaka:", pustaka.shape)

    # ------------------------------------------------------------- CLEANING
    pustaka = pustaka.drop_duplicates(subset=["User-ID", "ISBN"], keep="last")
    if HAPUS_RATING_0:
        pustaka = pustaka[pustaka["Book-Rating"] > 0]
    jumlah_user = pustaka["User-ID"].value_counts()
    pustaka = pustaka[pustaka["User-ID"].isin(jumlah_user[jumlah_user >= MIN_RATING_USER].index)].copy()
    print("Setelah cleaning:", pustaka.shape, "| user:", pustaka["User-ID"].nunique(),
          "| buku:", pustaka["ISBN"].nunique())

    # ------------------------------------------------------------ SPLITTING
    pustaka = pustaka.sample(frac=1, random_state=SEED)
    pustaka["urutan"] = pustaka.groupby("User-ID").cumcount(ascending=False)
    train = pustaka[pustaka["urutan"] >= 2].reset_index(drop=True)
    print("Training:", train.shape)

    # ----------------------------------------------- POPULARITY (per ISBN)
    book_stats = train.groupby("ISBN").agg(
        rating_count=("Book-Rating", "count"),
        rating_mean=("Book-Rating", "mean"),
    )
    C = train["Book-Rating"].mean()
    m = book_stats["rating_count"].quantile(0.75)
    book_stats["popularity"] = (
        book_stats["rating_count"] / (book_stats["rating_count"] + m) * book_stats["rating_mean"]
        + m / (book_stats["rating_count"] + m) * C
    )

    # ------------------------------------------- COLLABORATIVE FILTERING SVD
    reader = Reader(rating_scale=(int(train["Book-Rating"].min()), 10))
    trainset = Dataset.load_from_df(train[["User-ID", "ISBN", "Book-Rating"]], reader).build_full_trainset()
    svd = SVD(n_factors=100, n_epochs=30, lr_all=0.005, reg_all=0.02, random_state=SEED)
    svd.fit(trainset)
    print("SVD selesai dilatih")

    cf_users = np.array([trainset.to_raw_uid(i) for i in range(trainset.n_users)], dtype=np.int64)
    cf_items = np.array([str(trainset.to_raw_iid(i)) for i in range(trainset.n_items)])
    np.savez_compressed(
        os.path.join(args.out, "svd.npz"),
        mu=np.float32(trainset.global_mean),
        bu=svd.bu.astype(np.float32),
        bi=svd.bi.astype(np.float32),
        pu=svd.pu.astype(np.float32),
        qi=svd.qi.astype(np.float32),
        users=cf_users,
        items=cf_items,
        min_rating=np.float32(trainset.rating_scale[0]),
        max_rating=np.float32(trainset.rating_scale[1]),
    )

    # ---------------------------------------------- CONTENT-BASED (TF-IDF)
    cb_books = (pustaka[["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]]
                .drop_duplicates(subset=["ISBN"]).reset_index(drop=True))
    for c in ["Book-Title", "Book-Author", "Publisher"]:
        cb_books[c] = cb_books[c].fillna("").astype(str)
    content = cb_books["Book-Title"] + " " + cb_books["Book-Author"] + " " + cb_books["Publisher"]

    tfidf = TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1, 2),
                            dtype=np.float32)
    tfidf_matrix = tfidf.fit_transform(content).tocsr()
    print("Ukuran TF-IDF:", tfidf_matrix.shape)
    save_npz(os.path.join(args.out, "tfidf.npz"), tfidf_matrix)

    # Tabel buku (urutan baris = urutan baris TF-IDF)
    books_out = cb_books.merge(book_stats[["rating_count", "rating_mean", "popularity"]],
                               left_on="ISBN", right_index=True, how="left")
    books_out["rating_count"] = books_out["rating_count"].fillna(0).astype(int)
    books_out["rating_mean"] = books_out["rating_mean"].fillna(C)
    books_out["popularity"] = books_out["popularity"].fillna(C)
    books_out = books_out.rename(columns={"Book-Title": "Title", "Book-Author": "Author",
                                          "Year-Of-Publication": "Year"})
    books_out.to_csv(os.path.join(args.out, "books.csv.gz"), index=False)

    # ----------------------------------------------- INTERAKSI TRAINING
    isbn_to_idx = {isbn: i for i, isbn in enumerate(cb_books["ISBN"])}
    np.savez_compressed(
        os.path.join(args.out, "interactions.npz"),
        user_id=train["User-ID"].values.astype(np.int64),
        book_idx=train["ISBN"].map(isbn_to_idx).values.astype(np.int32),
        rating=train["Book-Rating"].values.astype(np.int8),
    )

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"best_alpha": BEST_ALPHA, "k": K, "min_rating_buku": MIN_RATING_BUKU}, f)

    print("Selesai. Isi folder:", args.out)
    for fn in sorted(os.listdir(args.out)):
        print(f"  {fn:20s} {os.path.getsize(os.path.join(args.out, fn)) / 1e6:8.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default="BX-Users.csv")
    ap.add_argument("--ratings", default="BX-Book-Ratings.csv")
    ap.add_argument("--books", default="BX-Books.csv")
    ap.add_argument("--out", default="artifacts")
    main(ap.parse_args())
