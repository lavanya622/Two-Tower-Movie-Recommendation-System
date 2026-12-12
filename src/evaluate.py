
import os
import pickle
import numpy as np
import pandas as pd
import torch

from model import TwoTowerRecommender

DEVICE = torch.device("cpu")
K = 10


def calculate_metrics(recommendations, relevant):
    hits = len(set(recommendations) & relevant)

    precision = hits / K
    recall = hits / len(relevant) if relevant else 0.0

    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, movie in enumerate(recommendations)
        if movie in relevant
    )

    ideal_hits = min(len(relevant), K)

    idcg = sum(
        1.0 / np.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    ndcg = dcg / idcg if idcg > 0 else 0.0

    return precision, recall, ndcg


def evaluate_recommender(recommendations_by_user, relevant_items):
    precisions = []
    recalls = []
    ndcgs = []

    for user_id, relevant in relevant_items.items():
        recommendations = recommendations_by_user.get(user_id, [])

        if not recommendations or not relevant:
            continue

        p, r, n = calculate_metrics(recommendations, relevant)

        precisions.append(p)
        recalls.append(r)
        ndcgs.append(n)

    return {
        "Precision@10": float(np.mean(precisions)),
        "Recall@10": float(np.mean(recalls)),
        "NDCG@10": float(np.mean(ndcgs)),
        "Users evaluated": len(precisions)
    }


def main():
    print("Loading evaluation data...")

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    movies = pd.read_csv("data/processed/movies.csv")
    popularity = pd.read_csv("data/processed/popularity.csv")

    with open("data/processed/mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    checkpoint = torch.load(
        "models/two_tower_model.pth",
        map_location=DEVICE
    )

    model = TwoTowerRecommender(
        num_users=checkpoint["num_users"],
        num_movies=checkpoint["num_movies"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    num_movies = mappings["num_movies"]

    print("Encoding movie catalog...")

    movie_ids = torch.arange(num_movies, device=DEVICE)

    with torch.no_grad():
        movie_vectors = model.encode_movies(movie_ids)

    seen_movies = (
        train.groupby("user_idx")["movie_idx"]
        .apply(set)
        .to_dict()
    )

    relevant_items = (
        test[
            (test["label"] == 1) &
            (test["user_idx"] >= 0) &
            (test["movie_idx"] >= 0)
        ]
        .groupby("user_idx")["movie_idx"]
        .apply(set)
        .to_dict()
    )

    # Popularity ranking baseline
    movie_to_idx = mappings["movie_to_idx"]

    popularity["movie_idx"] = popularity["movie_id"].map(movie_to_idx)
    popularity = popularity.dropna(subset=["movie_idx"]).copy()
    popularity["movie_idx"] = popularity["movie_idx"].astype(int)

    popular_movie_ids = popularity.sort_values(
        "positive_interactions",
        ascending=False
    )["movie_idx"].tolist()

    two_tower_recommendations = {}
    popularity_recommendations = {}

    print("Generating full-catalog recommendations...")

    for user_id in relevant_items:
        seen = seen_movies.get(user_id, set())

        # Two-Tower ranking
        user_tensor = torch.tensor(
            [user_id], dtype=torch.long, device=DEVICE
        )

        with torch.no_grad():
            user_vector = model.encode_users(user_tensor)
            scores = (user_vector @ movie_vectors.T).squeeze(0)

        if seen:
            seen_tensor = torch.tensor(
                list(seen), dtype=torch.long, device=DEVICE
            )
            scores[seen_tensor] = -float("inf")

        top_items = torch.topk(
            scores,
            k=min(K, num_movies - len(seen))
        ).indices.cpu().tolist()

        two_tower_recommendations[user_id] = top_items

        # Popularity baseline with same seen-item filtering
        popular_items = [
            movie for movie in popular_movie_ids
            if movie not in seen
        ][:K]

        popularity_recommendations[user_id] = popular_items

    two_tower_metrics = evaluate_recommender(
        two_tower_recommendations,
        relevant_items
    )

    popularity_metrics = evaluate_recommender(
        popularity_recommendations,
        relevant_items
    )

    print("\n" + "=" * 48)
    print("FULL-CATALOG TOP-10 EVALUATION")
    print("=" * 48)

    print("\nTWO-TOWER MODEL")
    for metric, value in two_tower_metrics.items():
        print(f"{metric}: {value:.4f}" if isinstance(value, float)
              else f"{metric}: {value}")

    print("\nPOPULARITY BASELINE")
    for metric, value in popularity_metrics.items():
        print(f"{metric}: {value:.4f}" if isinstance(value, float)
              else f"{metric}: {value}")

    os.makedirs("outputs", exist_ok=True)

    comparison = pd.DataFrame([
        {"Model": "Two-Tower", **two_tower_metrics},
        {"Model": "Popularity Baseline", **popularity_metrics}
    ])

    comparison.to_csv(
        "outputs/model_comparison.csv",
        index=False
    )

    recommendation_rows = []

    for user_id, items in two_tower_recommendations.items():
        for rank, movie_idx in enumerate(items, start=1):
            recommendation_rows.append({
                "user_idx": user_id,
                "movie_idx": movie_idx,
                "rank": rank
            })

    pd.DataFrame(recommendation_rows).to_csv(
        "outputs/top10_recommendations.csv",
        index=False
    )

    print("\nSaved:")
    print("outputs/model_comparison.csv")
    print("outputs/top10_recommendations.csv")


if __name__ == "__main__":
    main()
