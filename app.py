import streamlit as st
import pandas as pd
import re
import html
import requests
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# konfigurasi halaman
st.set_page_config(
    page_title="Rekomendasi Film",
    page_icon=":material/movie:",
    layout="wide"
)


# warna dan tampilan
st.markdown("""
<style>
.stApp {
    background-color: #f9f4ef;
    color: #020826;
}

h1, h2, h3, h4 {
    color: #020826 !important;
}

p, label {
    color: #716040;
}

section[data-testid="stSidebar"] {
    background-color: #eaddcf;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #8c7851;
    color: #fffffe;
    border: 1px solid #8c7851;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #020826;
    color: #fffffe;
    border-color: #020826;
}

.stTextInput input {
    background-color: #fffffe;
    color: #020826;
    border: 1px solid #eaddcf;
    border-radius: 9px;
}

div[data-testid="stMetric"] {
    background-color: #fffffe;
    border: 1px solid #eaddcf;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetric"] label {
    color: #716040;
}

div[data-testid="stMetricValue"] {
    color: #020826;
}

hr {
    border-color: #eaddcf;
}

.hero {
    background-color: #eaddcf;
    padding: 30px;
    border-radius: 15px;
    margin-bottom: 25px;
}

.hero-title {
    color: #020826;
    font-size: 32px;
    font-weight: 700;
}

.hero-description {
    color: #716040;
    font-size: 15px;
    margin-top: 10px;
}

.movie-card {
    background-color: #fffffe;
    border: 1px solid #eaddcf;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
}

.movie-title {
    color: #020826;
    font-size: 18px;
    font-weight: 700;
}

.movie-genre {
    color: #716040;
    font-size: 14px;
    margin-top: 7px;
}

.movie-score {
    color: #8c7851;
    font-size: 13px;
    font-weight: 600;
    margin-top: 10px;
}

.footer {
    text-align: center;
    color: #716040;
    font-size: 12px;
    padding: 20px 0;
}
</style>
""", unsafe_allow_html=True)


# ikon outline
def tampilkan_ikon(nama, ukuran=28):
    ikon = {
        "film": """
            <rect x="3" y="3" width="18" height="18" rx="2"/>
            <path d="M7 3v18 M17 3v18 M3 8h4 M3 16h4 M17 8h4 M17 16h4"/>
        """,
        "search": """
            <circle cx="11" cy="11" r="7"/>
            <path d="m20 20-4-4"/>
        """,
        "filter": """
            <path d="M4 7h16 M7 12h10 M10 17h4"/>
            <circle cx="9" cy="7" r="1.5"/>
            <circle cx="15" cy="12" r="1.5"/>
        """
    }

    svg = f"""
    <svg width="{ukuran}" height="{ukuran}"
         viewBox="0 0 24 24"
         fill="none"
         stroke="#020826"
         stroke-width="1.6"
         stroke-linecap="round"
         stroke-linejoin="round"
         xmlns="http://www.w3.org/2000/svg">
         {ikon[nama]}
    </svg>
    """

    st.html(svg)

# mengambil poster dari tmdb
@st.cache_data(ttl=86400)
def ambil_poster(movie_id):
    try:
        api_key = st.secrets["TMDB_API_KEY"]

        url = f"https://api.themoviedb.org/3/movie/{int(movie_id)}"

        response = requests.get(
            url,
            params={"api_key": api_key},
            timeout=10
        )

        if response.status_code != 200:
            return None

        data = response.json()
        poster_path = data.get("poster_path")

        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"

        return None

    except Exception:
        return None

# memuat dataset
@st.cache_data
def muat_dataset():
    lokasi = Path(__file__).parent / "dataset_film_bersih.csv"
    data = pd.read_csv(lokasi, encoding="utf-8-sig")

    for kolom in ["title", "genres"]:
        if kolom not in data.columns:
            raise ValueError(f"Kolom {kolom} tidak ditemukan.")

    for kolom in ["genres", "keywords", "overview"]:
        if kolom not in data.columns:
            data[kolom] = ""

        data[kolom] = data[kolom].fillna("").astype(str)

    data["title"] = data["title"].fillna("").astype(str)

    if "content" not in data.columns:
        data["content"] = (
            data["genres"] + " " +
            data["keywords"] + " " +
            data["overview"]
        )

    data["content"] = data["content"].fillna("").astype(str)

    return data.reset_index(drop=True)


# tf-idf
@st.cache_resource
def bangun_model(teks_film):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(teks_film)

    return vectorizer, matrix


# memuat data dan model
try:
    film = muat_dataset()
    tfidf, tfidf_matrix = bangun_model(
        tuple(film["content"].tolist())
    )

except Exception as error:
    st.error(f"Terjadi kesalahan: {error}")
    st.stop()


# pencarian judul
def cari_judul(judul):
    judul = judul.strip()

    hasil = film[
        film["title"].str.lower() == judul.lower()
    ]

    if hasil.empty:
        hasil = film[
            film["title"].str.contains(
                re.escape(judul),
                case=False,
                na=False
            )
        ]

    return hasil


# rekomendasi film
def rekomendasi_film(judul, jumlah=5):
    cocok = cari_judul(judul)

    if cocok.empty or len(cocok) > 1:
        return None

    indeks = cocok.index[0]

    skor = cosine_similarity(
        tfidf_matrix[indeks],
        tfidf_matrix
    ).flatten()

    urutan = skor.argsort()[::-1]
    urutan = [i for i in urutan if i != indeks][:jumlah]

    hasil = film.iloc[urutan][
    ["id", "title", "genres", "overview"]
].copy()

    hasil["similarity_score"] = [
        round(float(skor[i]), 3)
        for i in urutan
    ]

    return hasil.reset_index(drop=True)


# pencarian genre
def cari_berdasarkan_genre(genre):
    hasil = film[
        film["genres"].str.contains(
            re.escape(genre),
            case=False,
            na=False
        )
    ]

    return hasil[["title", "genres"]].reset_index(drop=True)


# header website
st.markdown("""
<div class="hero">
    <div style="display:flex; align-items:center; gap:12px;">
        <svg width="38" height="38"
             viewBox="0 0 24 24"
             fill="none"
             stroke="#020826"
             stroke-width="1.6"
             stroke-linecap="round"
             stroke-linejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="2"/>
            <path d="M7 3v18 M17 3v18 M3 8h4 M3 16h4 M17 8h4 M17 16h4"/>
        </svg>
        <div class="hero-title">Movie Recommendation</div>
    </div>
    <div class="hero-description">
        Temukan film menarik berdasarkan kemiripan genre,
        keywords, dan sinopsis.
    </div>
</div>
""", unsafe_allow_html=True)


# navigasi
menu = st.radio(
    "Menu",
    ["Rekomendasi Film", "Cari Berdasarkan Genre"],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# halaman rekomendasi
if menu == "Rekomendasi Film":

    tampilkan_ikon("search")
    st.subheader("Temukan Film Favoritmu")

    st.write(
        "Masukkan judul film untuk mendapatkan lima "
        "rekomendasi film yang memiliki kemiripan."
    )

    with st.form("form_rekomendasi"):
        judul = st.text_input(
            "Judul film",
            placeholder="Contoh: Avatar, Titanic, Inception"
        )

        cari = st.form_submit_button(
            "Cari Rekomendasi",
            use_container_width=True
        )

    if cari:
        if not judul.strip():
            st.warning("Silakan masukkan judul film.")
            st.session_state.pop("hasil_rekomendasi", None)

        else:
            cocok = cari_judul(judul)

            if cocok.empty:
                st.error("Judul film tidak ditemukan.")
                st.session_state.pop("hasil_rekomendasi", None)

            elif len(cocok) > 1:
                st.session_state["pilihan_film"] = (
                    cocok["title"].drop_duplicates().tolist()
                )
                st.session_state.pop("hasil_rekomendasi", None)

            else:
                st.session_state["judul_terpilih"] = cocok.iloc[0]["title"]
                st.session_state["hasil_rekomendasi"] = rekomendasi_film(judul)
                st.session_state.pop("pilihan_film", None)

    if "pilihan_film" in st.session_state:
        pilihan = st.selectbox(
            "Pilih judul film yang dimaksud",
            st.session_state["pilihan_film"]
        )

        if st.button("Tampilkan Rekomendasi"):
            st.session_state["judul_terpilih"] = pilihan
            st.session_state["hasil_rekomendasi"] = rekomendasi_film(pilihan)
            st.session_state.pop("pilihan_film", None)
            st.rerun()

    if "hasil_rekomendasi" in st.session_state:
        hasil = st.session_state["hasil_rekomendasi"]
        judul_pilihan = st.session_state["judul_terpilih"]

        st.divider()
        st.subheader(f"Rekomendasi untuk {judul_pilihan}")

        if hasil is not None and not hasil.empty:
        for nomor, baris in hasil.iterrows():
        poster = ambil_poster(baris["id"])

        kolom_poster, kolom_info = st.columns([1, 3])

        with kolom_poster:
            if poster:
                st.image(poster, use_container_width=True)
            else:
                st.caption("Poster tidak tersedia")

        with kolom_info:
            st.markdown(
                f"**{nomor + 1}. {html.escape(str(baris['title']))}**"
            )
            st.write(f"Genre: {baris['genres']}")
            st.write(f"Sinopsis: {baris['overview']}")
            st.write(
                f"Similarity Score: {baris['similarity_score']:.3f}"
            )

        st.divider()
                nama = html.escape(str(baris["title"]))
                genre = html.escape(str(baris["genres"]))
                skor = baris["similarity_score"]

                st.markdown(f"""
                <div class="movie-card">
                    <div class="movie-title">
                        {nomor + 1}. {nama}
                    </div>
                    <div class="movie-genre">
                        Genre: {genre}
                    </div>
                    <div class="movie-score">
                        Similarity Score: {skor:.3f}
                    </div>
                </div>
                """, unsafe_allow_html=True)


# halaman pencarian genre
elif menu == "Cari Berdasarkan Genre":

    tampilkan_ikon("filter")
    st.subheader("Jelajahi Film Berdasarkan Genre")

    st.write(
        "Pilih genre untuk melihat daftar film "
        "yang tersedia dalam dataset."
    )

    daftar_genre = [
        "Action", "Adventure", "Animation", "Comedy",
        "Crime", "Documentary", "Drama", "Family",
        "Fantasy", "Foreign", "History", "Horror",
        "Music", "Mystery", "Romance", "Science Fiction",
        "TV Movie", "Thriller", "War", "Western"
    ]

    with st.form("form_genre"):
        genre = st.selectbox("Pilih genre film", daftar_genre)

        cari_genre = st.form_submit_button(
            "Cari Film",
            use_container_width=True
        )

    if cari_genre:
        hasil_genre = cari_berdasarkan_genre(genre)

        if hasil_genre.empty:
            st.warning("Film dengan genre tersebut tidak ditemukan.")

        else:
            st.success(
                f"Ditemukan {len(hasil_genre)} film dengan genre {genre}."
            )

            st.dataframe(
                hasil_genre,
                use_container_width=True,
                hide_index=True
            )


# informasi sistem
st.divider()
st.subheader("Informasi Sistem")

kolom1, kolom2 = st.columns(2)

with kolom1:
    st.metric("Jumlah Film", f"{len(film):,}")

with kolom2:
    st.metric("Jumlah Fitur TF-IDF", f"{tfidf_matrix.shape[1]:,}")

st.markdown("""
<div class="footer">
    Sistem Rekomendasi Film
    <br>
    Content-Based Filtering | TF-IDF | Cosine Similarity
</div>
""", unsafe_allow_html=True)
