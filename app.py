
import sys
import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import torch
import plotly.express as px

BASE = Path(__file__).parent
DATA = BASE / "data" / "processed"
MODEL_PATH = BASE / "models" / "two_tower_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sys.path.append(str(BASE / "src"))
from model import TwoTowerRecommender

st.set_page_config(
    page_title="MovieLens Intelligence",
    page_icon="🎬",
    layout="wide"
)

# ---------------- PROFESSIONAL THEME ----------------
st.markdown("""
<style>
.stApp {
    background: #0b1020;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background: #111827;
}
.block-container {
    padding-top: 2rem;
    max-width: 1400px;
}
h1, h2, h3 {
    color: #f8fafc;
}
.metric-card {
    background: linear-gradient(135deg,#18243a,#111827);
    border: 1px solid #26364f;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 10px;
}
.metric-label {
    color: #94a3b8;
    font-size: 14px;
}
.metric-value {
    color: #f8fafc;
    font-size: 28px;
    font-weight: 700;
}
.movie-card {
    background: #151f32;
    border: 1px solid #2b3a52;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
}
div.stButton > button {
    background: #6366f1;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.6rem 1rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    with open(DATA / "mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    movies = pd.read_csv(DATA / "movies.csv")
    train = pd.read_csv(DATA / "train.csv")

    return mappings, movies, train

@st.cache_resource
def load_model():
    mappings, _, _ = load_data()

    model = TwoTowerRecommender(
        mappings["num_users"],
        mappings["num_movies"]
    ).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    return model

def get_popularity(mappings, movies, train):
    movie2idx = mappings["movie_to_idx"]
    idx2movie = {v: k for k, v in movie2idx.items()}

    if "label" in train.columns:
        positive = train[train["label"] == 1]
    else:
        positive = train[train["rating"] >= 4]

    counts = positive["movie_idx"].value_counts()

    rows = []
    for movie_idx, count in counts.items():
        movie_id = idx2movie.get(movie_idx)
        if movie_id is not None:
            rows.append({
                "movie_id": movie_id,
                "popularity": int(count)
            })

    popularity = pd.DataFrame(rows)

    return movies.merge(popularity, on="movie_id", how="left").fillna(
        {"popularity": 0}
    )

def recommend_for_user(user_id, mappings, movies, train, model):
    user_idx = mappings["user_to_idx"][user_id]
    movie2idx = mappings["movie_to_idx"]
    idx2movie = {v: k for k, v in movie2idx.items()}

    num_movies = mappings["num_movies"]

    watched = set(
        train.loc[
            train["user_idx"] == user_idx, "movie_idx"
        ].tolist()
    )

    users = torch.full(
        (num_movies,), user_idx, dtype=torch.long, device=DEVICE
    )
    items = torch.arange(
        num_movies, dtype=torch.long, device=DEVICE
    )

    with torch.no_grad():
        scores = model(users, items).flatten().cpu()

    for idx in watched:
        if 0 <= idx < num_movies:
            scores[idx] = float("-inf")

    available = num_movies - len(
        [x for x in watched if 0 <= x < num_movies]
    )

    if available <= 0:
        return pd.DataFrame()

    top = torch.topk(scores, min(10, available)).indices.tolist()

    results = []
    for rank, idx in enumerate(top, 1):
        movie_id = idx2movie[idx]
        row = movies[movies["movie_id"] == movie_id]

        if not row.empty:
            movie = row.iloc[0]
            results.append({
                "Rank": rank,
                "Title": movie["title"],
                "Genres": movie["genres"],
                "Score": round(float(scores[idx]), 4)
            })

    return pd.DataFrame(results)

def recommend_new_user(selected_genres, popularity_df):
    candidates = popularity_df.copy()

    def genre_score(genres):
        movie_genres = set(str(genres).split("|"))
        matches = len(movie_genres.intersection(selected_genres))
        return matches

    candidates["genre_match"] = candidates["genres"].apply(genre_score)

    candidates = candidates[
        candidates["genre_match"] > 0
    ].sort_values(
        ["genre_match", "popularity"],
        ascending=False
    ).head(10)

    return candidates[["title", "genres", "popularity"]].reset_index(
        drop=True
    )

# ---------------- SIDEBAR ----------------
st.sidebar.title("🎬 MovieLens")
st.sidebar.caption("Recommendation Intelligence Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Personalized Recommendations",
        "New User Experience",
        "Movie Explorer"
    ]
)

st.sidebar.divider()
st.sidebar.caption(f"Compute device: {DEVICE}")

# ---------------- MAIN APP ----------------
st.title("🎬 MovieLens Intelligence")
st.caption(
    "Deep Learning Powered Movie Recommendation Platform"
)

try:
    mappings, movies, train = load_data()
    model = load_model()
    popularity_df = get_popularity(mappings, movies, train)

    # ---------------- OVERVIEW ----------------
    if page == "Overview":
        st.subheader("System Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Movies", f"{len(movies):,}")
        col2.metric("Mapped Users", f"{mappings['num_users']:,}")
        col3.metric("Training Interactions", f"{len(train):,}")
        col4.metric("Model", "Two-Tower")

        st.divider()
        st.subheader("Model Evaluation")

        comparison_path = BASE / "outputs" / "model_comparison.csv"

        if comparison_path.exists():
            comparison = pd.read_csv(comparison_path)

            metric_columns = [
                "Precision@10", "Recall@10", "NDCG@10"
            ]

            if all(c in comparison.columns for c in metric_columns):
                st.dataframe(
                    comparison,
                    use_container_width=True,
                    hide_index=True
                )

                if "Model" in comparison.columns:
                    chart_data = comparison.melt(
                        id_vars="Model",
                        value_vars=metric_columns,
                        var_name="Metric",
                        value_name="Score"
                    )

                    fig = px.bar(
                        chart_data,
                        x="Metric",
                        y="Score",
                        color="Model",
                        barmode="group",
                        template="plotly_dark",
                        title="Two-Tower vs Popularity Baseline"
                    )
                    fig.update_layout(
                        paper_bgcolor="#0b1020",
                        plot_bgcolor="#0b1020"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run python src/evaluate.py to create evaluation metrics.")

        st.subheader("System Architecture")

        st.markdown("""
        **User Input → User Tower → User Embedding**

        **Movie Catalog → Movie Tower → Movie Embedding**

        **Embedding Similarity → Ranking → Top-10 Recommendations**
        """)

    # ---------------- EXISTING USER ----------------
    elif page == "Personalized Recommendations":
        st.subheader("Personalized Recommendations")
        st.write("Choose an existing MovieLens user.")

        user_ids = sorted(mappings["user_to_idx"].keys())

        selected_user = st.selectbox(
            "MovieLens User ID",
            user_ids
        )

        if st.button("Generate Recommendations"):
            with st.spinner("Finding movies for this user..."):
                result = recommend_for_user(
                    selected_user, mappings, movies, train, model
                )

            if result.empty:
                st.warning("No unseen movies available.")
            else:
                st.success("Recommendations generated!")

                for _, row in result.iterrows():
                    st.markdown(
                        f"""
                        <div class="movie-card">
                        <b>#{row['Rank']} &nbsp; {row['Title']}</b><br>
                        <span style="color:#94a3b8">
                        {row['Genres']}
                        </span><br>
                        <span style="color:#a5b4fc">
                        Recommendation score: {row['Score']}
                        </span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.download_button(
                    "Download Recommendations",
                    result.to_csv(index=False).encode("utf-8"),
                    file_name=f"user_{selected_user}_recommendations.csv",
                    mime="text/csv"
                )

    # ---------------- NEW USER ----------------
    elif page == "New User Experience":
        st.subheader("Discover Movies")
        st.write(
            "New user ki previous watch history undadu. "
            "Mee favourite genres select chesukondi."
        )

        all_genres = sorted({
            genre
            for values in movies["genres"].dropna()
            for genre in str(values).split("|")
            if genre != "(no genres listed)"
        })

        selected_genres = st.multiselect(
            "Choose your favourite genres",
            all_genres
        )

        if st.button("Find Movies"):
            if not selected_genres:
                st.warning("Please select at least one genre.")
            else:
                result = recommend_new_user(
                    selected_genres, popularity_df
                )

                if result.empty:
                    st.info("No matching movies found.")
                else:
                    st.success("Movies selected using genre and popularity fallback.")
                    st.dataframe(
                        result,
                        use_container_width=True,
                        hide_index=True
                    )

    # ---------------- MOVIE EXPLORER ----------------
    elif page == "Movie Explorer":
        st.subheader("Movie Catalog Explorer")

        query = st.text_input("Search by movie title")

        genre_filter = st.selectbox(
            "Filter by genre",
            ["All"] + sorted({
                genre
                for values in movies["genres"].dropna()
                for genre in str(values).split("|")
            })
        )

        filtered = movies.copy()

        if query:
            filtered = filtered[
                filtered["title"].str.contains(
                    query, case=False, na=False
                )
            ]

        if genre_filter != "All":
            filtered = filtered[
                filtered["genres"].str.contains(
                    genre_filter, regex=False, na=False
                )
            ]

        st.write(f"Showing {len(filtered)} movies")
        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

except Exception as error:
    st.error(f"Unable to load dashboard: {error}")
    st.info(
        "Check dataset files, model checkpoint and evaluation outputs."
    )