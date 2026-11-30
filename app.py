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
        judul_pilihan = st.session_state.get("judul_terpilih", "")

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

                    sinopsis = str(baris.get("overview", "")).strip()
                    if sinopsis:
                        st.write(f"Sinopsis: {sinopsis}")
                    else:
                        st.write("Sinopsis tidak tersedia.")

                    st.write(
                        f"Similarity Score: {baris['similarity_score']:.3f}"
                    )

                st.divider()
        else:
            st.warning("Rekomendasi film belum tersedia.")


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
