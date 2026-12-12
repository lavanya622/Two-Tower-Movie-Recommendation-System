
import os
import pickle
import pandas as pd
import numpy as np

# Project paths
DATA_DIR = "data/ml-1m"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    print("Loading MovieLens 1M dataset...")

    ratings = pd.read_csv(
        f"{DATA_DIR}/ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"]
    )

    movies = pd.read_csv(
        f"{DATA_DIR}/movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movie_id", "title", "genres"]
    )

    users = pd.read_csv(
        f"{DATA_DIR}/users.dat",
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip_code"]
    )

    return ratings, movies, users


def temporal_split(ratings):
    print("Creating chronological train/test split...")

    ratings = ratings.sort_values(
        ["user_id", "timestamp"]
    ).copy()

    train_parts = []
    test_parts = []

    for _, group in ratings.groupby("user_id"):
        split_index = int(len(group) * 0.8)

        if split_index <= 0 or split_index >= len(group):
            train_parts.append(group)
        else:
            train_parts.append(group.iloc[:split_index])
            test_parts.append(group.iloc[split_index:])

    train = pd.concat(train_parts).copy()
    test = pd.concat(test_parts).copy()

    return train, test


def create_mappings(train, test):
    print("Creating user and movie ID mappings...")

    # Map only entities observed in training data
    user_ids = sorted(train["user_id"].unique())
    movie_ids = sorted(train["movie_id"].unique())

    user_to_idx = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    movie_to_idx = {
        movie_id: index
        for index, movie_id in enumerate(movie_ids)
    }

    for df in [train, test]:
        df["user_idx"] = df["user_id"].map(user_to_idx)
        df["movie_idx"] = df["movie_id"].map(movie_to_idx)

        df["cold_start_user"] = df["user_idx"].isna()
        df["cold_start_item"] = df["movie_idx"].isna()

    # Fill unknown IDs with -1 for safe integer conversion
    for df in [train, test]:
        df["user_idx"] = df["user_idx"].fillna(-1).astype(int)
        df["movie_idx"] = df["movie_idx"].fillna(-1).astype(int)

    mappings = {
        "user_to_idx": user_to_idx,
        "movie_to_idx": movie_to_idx,
        "num_users": len(user_to_idx),
        "num_movies": len(movie_to_idx)
    }

    return train, test, mappings


def main():
    ratings, movies, users = load_data()

    print("\nDataset statistics:")
    print("Ratings:", ratings.shape)
    print("Movies:", movies.shape)
    print("Users:", users.shape)

    train, test = temporal_split(ratings)

    train, test, mappings = create_mappings(train, test)

    # Positive interaction means rating >= 4
    train["label"] = (train["rating"] >= 4).astype("float32")
    test["label"] = (test["rating"] >= 4).astype("float32")

    # Save processed datasets
    train.to_csv(
        f"{OUTPUT_DIR}/train.csv",
        index=False
    )

    test.to_csv(
        f"{OUTPUT_DIR}/test.csv",
        index=False
    )

    movies.to_csv(
        f"{OUTPUT_DIR}/movies.csv",
        index=False
    )

    users.to_csv(
        f"{OUTPUT_DIR}/users.csv",
        index=False
    )

    with open(
        f"{OUTPUT_DIR}/mappings.pkl",
        "wb"
    ) as file:
        pickle.dump(mappings, file)

    # Popularity baseline from training data only
    popularity = (
        train[train["label"] == 1]
        .groupby("movie_id")
        .size()
        .sort_values(ascending=False)
        .rename("positive_interactions")
        .reset_index()
    )

    popularity.to_csv(
        f"{OUTPUT_DIR}/popularity.csv",
        index=False
    )

    print("\n" + "=" * 45)
    print("PREPROCESSING COMPLETED")
    print("=" * 45)

    print("Training interactions:", len(train))
    print("Testing interactions:", len(test))
    print("Mapped users:", mappings["num_users"])
    print("Mapped movies:", mappings["num_movies"])

    print(
        "Cold-start test users:",
        int(test["cold_start_user"].sum())
    )

    print(
        "Cold-start test movies:",
        int(test["cold_start_item"].sum())
    )

    print("Positive training interactions:", int(train["label"].sum()))
    print("Positive testing interactions:", int(test["label"].sum()))

    print("\nSaved files in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
