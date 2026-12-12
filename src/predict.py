
import pickle
import torch
import pandas as pd

from model import TwoTowerRecommender

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "models/two_tower_model.pth"
DATA_DIR = "data/processed"


def main():
    print("Loading recommendation system...")

    # Load mappings
    with open(f"{DATA_DIR}/mappings.pkl", "rb") as file:
        mappings = pickle.load(file)

    user2idx = mappings["user_to_idx"]
    movie2idx = mappings["movie_to_idx"]

    num_users = mappings["num_users"]
    num_movies = mappings["num_movies"]

    idx2movie = {idx: movie for movie, idx in movie2idx.items()}

    # Load data
    movies = pd.read_csv(f"{DATA_DIR}/movies.csv")
    train = pd.read_csv(f"{DATA_DIR}/train.csv")

    # Get original MovieLens user ID
    try:
        user_id = int(input("Enter MovieLens User ID (1-6040): "))
    except ValueError:
        print("Please enter a valid numeric user ID.")
        return

    if user_id not in user2idx:
        print("User ID not found in training data.")
        return

    user_idx = user2idx[user_id]

    # Find movies already watched by this user
    watched = set(
        train.loc[train["user_idx"] == user_idx, "movie_idx"].tolist()
    )

    # Load trained model
    model = TwoTowerRecommender(num_users, num_movies).to(DEVICE)

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    print("Generating personalized recommendations...")

    # Score all movies for this user
    user_tensor = torch.full(
        (num_movies,), user_idx, dtype=torch.long, device=DEVICE
    )

    movie_tensor = torch.arange(
        num_movies, dtype=torch.long, device=DEVICE
    )

    with torch.no_grad():
        scores = model(user_tensor, movie_tensor).flatten().cpu()

    # Exclude already watched movies
    for movie_idx in watched:
        if 0 <= movie_idx < num_movies:
            scores[movie_idx] = float("-inf")

    available_movies = num_movies - len(
        [m for m in watched if 0 <= m < num_movies]
    )

    if available_movies <= 0:
        print("No unseen movies available for recommendation.")
        return

    top_k = min(10, available_movies)

    top_indices = torch.topk(scores, k=top_k).indices.tolist()

    # Build recommendation list
    recommendations = []

    for rank, movie_idx in enumerate(top_indices, start=1):
        original_movie_id = idx2movie[movie_idx]

        movie_info = movies[movies["movie_id"] == original_movie_id]

        if movie_info.empty:
            continue

        row = movie_info.iloc[0]

        recommendations.append({
            "Rank": rank,
            "Movie ID": original_movie_id,
            "Title": row["title"],
            "Genres": row["genres"],
            "Score": round(scores[movie_idx].item(), 4)
        })

    result = pd.DataFrame(recommendations)

    print("\n" + "=" * 60)
    print(f"PERSONALIZED RECOMMENDATIONS FOR USER {user_id}")
    print("=" * 60)

    if result.empty:
        print("No recommendations available.")
    else:
        print(result.to_string(index=False))

        result.to_csv(
            f"outputs/user_{user_id}_recommendations.csv",
            index=False
        )

        print(
            f"\nRecommendations saved to "
            f"outputs/user_{user_id}_recommendations.csv"
        )


if __name__ == "__main__":
    main()
