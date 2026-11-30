import csv
import time
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from surprise import Dataset, Reader, SVD, accuracy

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Book Recommendation | Hybrid Method", page_icon="📚", layout="wide")

st.title("📚 Book Recommendation System")
st.caption("Hybrid-Based Method: Collaborative Filtering (SVD) + Content-Based Filtering (TF-IDF)")

with st.sidebar:
    st.header("⚙️ Pengaturan Model")
    hapus_rating_0 = st.checkbox("Hapus rating 0", value=True, help="Rating 0 pada Book-Crossing diperlakukan sebagai interaksi tanpa penilaian.")
    min_rating_user = st.number_input("Minimal rating per user", min_value=1, max_value=100, value=5, step=1)
    min_rating_buku = st.number_input("Minimal interaksi buku", min_value=1, max_value=1000, value=5, step=1)
    n_negatif = st.number_input("Jumlah kandidat negatif", min_value=10, max_value=500, value=100, step=10)
    n_eval = st.number_input("Maksimal kasus evaluasi", min_value=50, max_value=5000, value=500, step=50,
                             help="Notebook awal menggunakan 5.000 kasus. Nilai lebih kecil mempercepat proses deployment.")
    k = st.number_input("K rekomendasi / evaluasi", min_value=1, max_value=50, value=10, step=1)
    max_features = st.number_input("Maksimal fitur TF-IDF", min_value=1000, max_value=50000, value=30000, step=1000)

st.markdown("### 1. Unggah dataset")
st.info("Unggah tiga file Book-Crossing dalam format CSV. Aplikasi ini tidak membutuhkan path lokal seperti `/content/` pada Google Colab.")
col1, col2, col3 = st.columns(3)
with col1:
    user_file = st.file_uploader("BX-Users.csv", type=["csv"], key="users")
with col2:
    rating_file = st.file_uploader("BX-Book-Ratings.csv", type=["csv"], key="ratings")
with col3:
    book_file = st.file_uploader("BX-Books.csv", type=["csv"], key="books")


def read_uploaded_csv(file, quoting=csv.QUOTE_MINIMAL):
    file.seek(0)
    return pd.read_csv(file, sep=";", encoding="latin-1", on_bad_lines="skip", quoting=quoting, low_memory=False)


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def prepare_and_train(user_df, rating_df, book_df, cfg):
    start = time.time()
    book_df.columns = book_df.columns.str.replace('"', '', regex=False)
    for col in book_df.columns:
        if pd.api.types.is_string_dtype(book_df[col]):
            book_df[col] = book_df[col].str.replace('"', '', regex=False)

    required = {
        "users": {"User-ID", "Age"},
        "ratings": {"User-ID", "ISBN", "Book-Rating"},
        "books": {"ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"},
    }
    for name, frame in [("users", user_df), ("ratings", rating_df), ("books", book_df)]:
        missing = required[name] - set(frame.columns)
        if missing:
            raise ValueError(f"Kolom pada dataset {name} tidak lengkap: {', '.join(sorted(missing))}")

    user_df["User-ID"] = user_df["User-ID"].astype(str).str.strip()
    rating_df["User-ID"] = rating_df["User-ID"].astype(str).str.strip()
    rating_df["ISBN"] = rating_df["ISBN"].astype(str).str.strip()
    book_df["ISBN"] = book_df["ISBN"].astype(str).str.strip()
    user_df["Age"] = safe_numeric(user_df["Age"])
    rating_df["Book-Rating"] = safe_numeric(rating_df["Book-Rating"])

    pustaka = rating_df.merge(book_df, on="ISBN", how="inner").merge(user_df, on="User-ID", how="inner")
    if pustaka.empty:
        raise ValueError("Hasil penggabungan dataset kosong. Periksa kolom ISBN dan User-ID pada ketiga file.")
    pustaka = pustaka.drop_duplicates(subset=["User-ID", "ISBN"], keep="last").copy()
    pustaka.loc[(pustaka["Age"] < 5) | (pustaka["Age"] > 100), "Age"] = np.nan
    pustaka["Age_Median"] = pustaka["Age"].fillna(pustaka["Age"].median())
    if cfg["hapus_rating_0"]:
        pustaka = pustaka[pustaka["Book-Rating"] > 0].copy()
    jumlah_user = pustaka["User-ID"].value_counts()
    pustaka = pustaka[pustaka["User-ID"].isin(jumlah_user[jumlah_user >= cfg["min_rating_user"]].index)].copy()
    if pustaka.empty:
        raise ValueError("Tidak ada data tersisa setelah cleaning. Coba kurangi minimal rating per user.")

    pustaka = pustaka.sample(frac=1, random_state=42).reset_index(drop=True)
    pustaka["urutan"] = pustaka.groupby("User-ID").cumcount(ascending=False)
    test = pustaka[pustaka["urutan"] == 0].reset_index(drop=True)
    validation = pustaka[pustaka["urutan"] == 1].reset_index(drop=True)
    train = pustaka[pustaka["urutan"] >= 2].reset_index(drop=True)
    if train.empty:
        raise ValueError("Data training kosong setelah splitting. Periksa jumlah rating per user.")

    # Popularity dihitung per ISBN agar konsisten dengan kandidat dan pemetaan buku.
    book_stats = train.groupby("ISBN").agg(
        rating_count=("Book-Rating", "count"),
        rating_mean=("Book-Rating", "mean"),
    )
    C = float(train["Book-Rating"].mean())
    m = float(book_stats["rating_count"].quantile(0.75))
    denominator = book_stats["rating_count"] + m
    if m == 0:
        book_stats["Popularity_Score"] = book_stats["rating_mean"]
    else:
        book_stats["Popularity_Score"] = (
            (book_stats["rating_count"] / denominator) * book_stats["rating_mean"]
            + (m / denominator) * C
        )
    book_stats = book_stats.sort_values("Popularity_Score", ascending=False)
    popularity_dict = book_stats["Popularity_Score"].to_dict()

    reader = Reader(rating_scale=(float(train["Book-Rating"].min()), 10))
    train_surprise = Dataset.load_from_df(train[["User-ID", "ISBN", "Book-Rating"]], reader).build_full_trainset()
    svd_model = SVD(n_factors=100, n_epochs=30, lr_all=0.005, reg_all=0.02, random_state=42)
    svd_model.fit(train_surprise)

    val_metrics = {}
    if not validation.empty:
        pred_val = svd_model.test(list(zip(validation["User-ID"], validation["ISBN"], validation["Book-Rating"])))
        val_metrics = {
            "RMSE": float(accuracy.rmse(pred_val, verbose=False)),
            "MAE": float(accuracy.mae(pred_val, verbose=False)),
        }

    book_features = pustaka[["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]].drop_duplicates(subset=["ISBN"]).reset_index(drop=True)
    for col in ["Book-Title", "Book-Author", "Publisher"]:
        book_features[col] = book_features[col].fillna("").astype(str)
    book_features["Content"] = book_features["Book-Title"] + " " + book_features["Book-Author"] + " " + book_features["Publisher"]
    cb_books = book_features.copy()
    tfidf = TfidfVectorizer(stop_words="english", max_features=int(cfg["max_features"]), ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(cb_books["Content"])
    isbn_to_idx = {isbn: idx for idx, isbn in enumerate(cb_books["ISBN"])}

    user_ids = train["User-ID"].unique()
    user_to_row = {u: i for i, u in enumerate(user_ids)}
    valid_rows = train["User-ID"].map(user_to_row).notna() & train["ISBN"].map(isbn_to_idx).notna()
    train_valid = train.loc[valid_rows].copy()
    rows = train_valid["User-ID"].map(user_to_row).astype(int).values
    cols = train_valid["ISBN"].map(isbn_to_idx).astype(int).values
    values = train_valid["Book-Rating"].values / 10
    bobot = csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(cb_books)))
    profile_matrix = normalize(bobot @ tfidf_matrix)

    all_books = [isbn for isbn in book_stats.index[book_stats["rating_count"] >= cfg["min_rating_buku"]] if isbn in isbn_to_idx]
    all_books_arr = np.array(all_books, dtype=object)
    train_seen = train.groupby("User-ID")["ISBN"].apply(set).to_dict()
    rng = np.random.default_rng(42)

    def predict_cf(user_id, isbn):
        return float(svd_model.predict(str(user_id), str(isbn)).est)

    def predict_cb_batch(user_id, isbns):
        scores = np.zeros(len(isbns))
        row = user_to_row.get(str(user_id))
        if row is None:
            return scores
        positions = [j for j, isbn in enumerate(isbns) if isbn in isbn_to_idx]
        if positions:
            indices = [isbn_to_idx[isbns[j]] for j in positions]
            scores[positions] = (tfidf_matrix[indices] @ profile_matrix[row].T).toarray().ravel()
        return scores

    def gabung_skor(cf_score, cb_score, alpha):
        cf_scaled = np.clip((np.asarray(cf_score) - 1) / 9, 0, 1)
        return alpha * cf_scaled + (1 - alpha) * np.asarray(cb_score)

    def get_candidates(user_id, positive_isbn):
        seen = train_seen.get(str(user_id), set())
        possible = [b for b in all_books if b not in seen and b != positive_isbn]
        if not possible:
            return [positive_isbn]
        sample_size = min(int(cfg["n_negatif"]), len(possible))
        negatives = rng.choice(possible, size=sample_size, replace=False).tolist()
        return [positive_isbn] + negatives

    def make_cases(data, max_cases):
        data = data[(data["Book-Rating"] >= 7) & (data["ISBN"].isin(set(all_books)))].copy()
        if max_cases is not None and len(data) > max_cases:
            data = data.sample(int(max_cases), random_state=42)
        cases = []
        for user_id, positive_isbn in zip(data["User-ID"], data["ISBN"]):
            candidates = get_candidates(str(user_id), positive_isbn)
            cases.append({
                "user_id": str(user_id),
                "CF": np.array([predict_cf(user_id, isbn) for isbn in candidates]),
                "CB": predict_cb_batch(str(user_id), candidates),
                "Popularity": np.array([popularity_dict.get(isbn, C) for isbn in candidates]),
                "Random": rng.random(len(candidates)),
            })
        return cases

    def evaluate_model(model_type, alpha=0.5, top_k=10, cases=None):
        precisions, recalls, ndcgs = [], [], []
        for case in cases or []:
            if model_type == "Hybrid":
                scores = gabung_skor(case["CF"], case["CB"], alpha)
            elif model_type == "CF":
                scores = np.clip((case["CF"] - 1) / 9, 0, 1)
            else:
                scores = case[model_type]
            rank = 1 + int(np.sum(scores[1:] >= scores[0]))
            hit = rank <= top_k
            precisions.append(float(hit) / top_k)
            recalls.append(float(hit))
            ndcgs.append(1 / np.log2(rank + 1) if hit else 0.0)
        if not precisions:
            return {"Precision@K": np.nan, "Recall@K": np.nan, "NDCG@K": np.nan}
        return {"Precision@K": float(np.mean(precisions)), "Recall@K": float(np.mean(recalls)), "NDCG@K": float(np.mean(ndcgs))}

    cases_validation = make_cases(validation, int(cfg["n_eval"]))
    cases_test = make_cases(test, int(cfg["n_eval"]))
    alphas = [round(float(a), 1) for a in np.arange(0, 1.01, 0.1)]
    alpha_rows = []
    for alpha in alphas:
        result = evaluate_model("Hybrid", alpha=alpha, top_k=int(cfg["k"]), cases=cases_validation)
        alpha_rows.append({"Alpha": alpha, "Beta": round(1 - alpha, 1), **result})
    results_df = pd.DataFrame(alpha_rows)
    if results_df["NDCG@K"].notna().any():
        best_alpha = float(results_df.loc[results_df["NDCG@K"].idxmax(), "Alpha"])
    else:
        best_alpha = 0.5

    comparison_rows = []
    for model_name in ["Random", "Popularity", "CF", "CB", "Hybrid"]:
        result = evaluate_model(model_name, alpha=best_alpha, top_k=int(cfg["k"]), cases=cases_test)
        comparison_rows.append({"Model": model_name, **result})
    comparison = pd.DataFrame(comparison_rows)

    def recommend_books(user_id, alpha=best_alpha, top_n=10):
        user_id = str(user_id)
        if user_id not in user_to_row:
            return pd.DataFrame(columns=["ISBN", "Book-Title", "Book-Author", "Skor_CF", "Skor_CB", "Score"])
        seen = train_seen.get(user_id, set())
        candidates = [isbn for isbn in all_books if isbn not in seen]
        if not candidates:
            return pd.DataFrame(columns=["ISBN", "Book-Title", "Book-Author", "Skor_CF", "Skor_CB", "Score"])
        cf = np.array([predict_cf(user_id, isbn) for isbn in candidates])
        cb = predict_cb_batch(user_id, candidates)
        recommendations = pd.DataFrame({
            "ISBN": candidates,
            "Skor_CF": np.clip((cf - 1) / 9, 0, 1),
            "Skor_CB": cb,
            "Score": gabung_skor(cf, cb, alpha),
        }).sort_values("Score", ascending=False).head(int(top_n))
        return recommendations.merge(cb_books[["ISBN", "Book-Title", "Book-Author"]], on="ISBN", how="left").reset_index(drop=True)

    return {
        "pustaka": pustaka, "train": train, "validation": validation, "test": test,
        "book_stats": book_stats, "val_metrics": val_metrics, "results_df": results_df,
        "best_alpha": best_alpha, "comparison": comparison, "recommend_books": recommend_books,
        "user_ids": sorted(user_to_row.keys()), "sample_users": train["User-ID"].drop_duplicates().head(10).tolist(),
        "elapsed": time.time() - start, "all_books_count": len(all_books),
    }


if "model_result" not in st.session_state:
    st.session_state.model_result = None

if st.button("🚀 Proses Data dan Latih Model", type="primary", disabled=not (user_file and rating_file and book_file)):
    config = {
        "hapus_rating_0": hapus_rating_0,
        "min_rating_user": int(min_rating_user),
        "min_rating_buku": int(min_rating_buku),
        "n_negatif": int(n_negatif),
        "n_eval": int(n_eval),
        "k": int(k),
        "max_features": int(max_features),
    }
    try:
        with st.spinner("Sedang membersihkan data, melatih SVD dan TF-IDF, serta mengevaluasi model. Proses dapat memerlukan waktu beberapa menit..."):
            users = read_uploaded_csv(user_file)
            ratings = read_uploaded_csv(rating_file)
            books = read_uploaded_csv(book_file, quoting=csv.QUOTE_NONE)
            st.session_state.model_result = prepare_and_train(users, ratings, books, config)
        st.success("Model berhasil dilatih dan evaluasi selesai!")
    except Exception as exc:
        st.session_state.model_result = None
        st.error(f"Proses gagal: {exc}")

result = st.session_state.model_result
if result is not None:
    st.divider()
    st.markdown("### 2. Ringkasan dataset")
    a, b, c, d = st.columns(4)
    a.metric("Total data", f"{len(result['pustaka']):,}")
    b.metric("Data training", f"{len(result['train']):,}")
    c.metric("Jumlah user", f"{result['pustaka']['User-ID'].nunique():,}")
    d.metric("Jumlah buku kandidat", f"{result['all_books_count']:,}")
    st.caption(f"Waktu proses: {result['elapsed']:.1f} detik")

    st.markdown("### 3. Evaluasi Collaborative Filtering (SVD)")
    if result["val_metrics"]:
        x, y = st.columns(2)
        x.metric("RMSE Validation", f"{result['val_metrics']['RMSE']:.4f}")
        y.metric("MAE Validation", f"{result['val_metrics']['MAE']:.4f}")
    else:
        st.warning("Data validation kosong; RMSE dan MAE tidak dapat dihitung.")

    st.markdown("### 4. Optimasi bobot Hybrid")
    st.write(f"Alpha terbaik berdasarkan NDCG@K validation: **{result['best_alpha']:.1f}** (Beta = **{1-result['best_alpha']:.1f}**).")
    st.dataframe(result["results_df"].sort_values("NDCG@K", ascending=False).round(4), use_container_width=True, hide_index=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(result["results_df"]["Alpha"], result["results_df"]["NDCG@K"], marker="o", label=f"NDCG@{int(k)}")
    ax.plot(result["results_df"]["Alpha"], result["results_df"]["Recall@K"], marker="^", label=f"Recall@{int(k)}")
    ax.plot(result["results_df"]["Alpha"], result["results_df"]["Precision@K"], marker="s", label=f"Precision@{int(k)}")
    ax.axvline(result["best_alpha"], color="gray", linestyle="--", label=f"Best alpha = {result['best_alpha']:.1f}")
    ax.set_xlabel("Alpha (0 = Content-Based, 1 = Collaborative Filtering)")
    ax.set_ylabel("Skor evaluasi")
    ax.set_title("Pengaruh bobot Hybrid terhadap kualitas rekomendasi (validation)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### 5. Perbandingan metode pada data test")
    st.dataframe(result["comparison"].sort_values("NDCG@K", ascending=False).round(4), use_container_width=True, hide_index=True)
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.barplot(data=result["comparison"], x="Model", y="Recall@K", ax=ax2)
    ax2.set_title(f"Hit Rate@{int(k)} pada data test")
    ax2.set_ylabel("Recall@K (Hit Rate)")
    st.pyplot(fig2)
    plt.close(fig2)

    st.markdown("### 6. Rekomendasi buku")
    user_options = result["user_ids"]
    selected_user = st.selectbox("Pilih User-ID", options=user_options, index=0)
    top_n = st.slider("Jumlah rekomendasi", min_value=5, max_value=30, value=10)
    alpha_recommend = st.slider("Bobot Alpha rekomendasi", min_value=0.0, max_value=1.0, value=float(result["best_alpha"]), step=0.1)
    if st.button("Tampilkan Rekomendasi"):
        recs = result["recommend_books"](selected_user, alpha=alpha_recommend, top_n=top_n)
        if recs.empty:
            st.warning("Tidak ada kandidat rekomendasi untuk user ini.")
        else:
            st.dataframe(recs[["Book-Title", "Book-Author", "Skor_CF", "Skor_CB", "Score"]].round(4), use_container_width=True, hide_index=True)
            csv_data = recs.to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ Unduh hasil rekomendasi (CSV)", data=csv_data, file_name=f"rekomendasi_user_{selected_user}.csv", mime="text/csv")

    st.markdown("### 7. Top 10 buku berdasarkan Popularity")
    top_books = result["book_stats"].head(10).reset_index().merge(
        result["pustaka"][["ISBN", "Book-Title", "Book-Author"]].drop_duplicates("ISBN"), on="ISBN", how="left"
    )
    st.dataframe(top_books[["Book-Title", "Book-Author", "rating_count", "rating_mean", "Popularity_Score"]].round(3), use_container_width=True, hide_index=True)

else:
    st.markdown("### Alur aplikasi")
    st.write("1. Unggah dataset pengguna, rating, dan buku.\n2. Atur parameter pada sidebar.\n3. Klik **Proses Data dan Latih Model**.\n4. Lihat hasil evaluasi, optimasi alpha, perbandingan metode, dan rekomendasi buku.")
    st.warning("Model belum dijalankan. Unggah ketiga dataset terlebih dahulu.")

st.divider()
st.caption("Hybrid Book Recommendation System | SVD + TF-IDF | Streamlit")
