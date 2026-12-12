
import os
import pickle
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model import TwoTowerRecommender

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

BATCH_SIZE = 2048
EPOCHS = 5
LEARNING_RATE = 0.001
NEGATIVES_PER_POSITIVE = 2

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


class RecommendationDataset(Dataset):
    def __init__(self, dataframe):
        self.users = torch.tensor(
            dataframe["user_idx"].values,
            dtype=torch.long
        )
        self.movies = torch.tensor(
            dataframe["movie_idx"].values,
            dtype=torch.long
        )
        self.labels = torch.tensor(
            dataframe["label"].values,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.users[index],
            self.movies[index],
            self.labels[index]
        )


def create_negative_samples(positive_df, all_train_df, num_movies):
    print("Generating negative samples...")

    user_positive = (
        all_train_df.groupby("user_idx")["movie_idx"]
        .apply(set)
        .to_dict()
    )

    sampled_rows = []

    for row in positive_df.itertuples(index=False):
        user_id = int(row.user_idx)
        positive_movie = int(row.movie_idx)

        sampled_rows.append({
            "user_idx": user_id,
            "movie_idx": positive_movie,
            "label": 1.0
        })

        watched = user_positive.get(user_id, set())
        available_count = num_movies - len(watched)

        if available_count <= 0:
            continue

        negatives = set()

        while len(negatives) < min(
            NEGATIVES_PER_POSITIVE, available_count
        ):
            candidate = random.randrange(num_movies)

            if candidate not in watched:
                negatives.add(candidate)

        for movie_id in negatives:
            sampled_rows.append({
                "user_idx": user_id,
                "movie_idx": movie_id,
                "label": 0.0
            })

    result = pd.DataFrame(sampled_rows)
    return result.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    print("Device:", DEVICE)

    train_df = pd.read_csv("data/processed/train.csv")

    train_df = train_df[
        (train_df["user_idx"] >= 0) &
        (train_df["movie_idx"] >= 0)
    ].copy()

    positive_df = train_df[train_df["label"] == 1].copy()

    with open("data/processed/mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    training_df = create_negative_samples(
        positive_df,
        train_df,
        mappings["num_movies"]
    )

    # User-level validation split
    training_df = training_df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    split = int(len(training_df) * 0.9)

    train_data = training_df.iloc[:split].copy()
    val_data = training_df.iloc[split:].copy()

    train_loader = DataLoader(
        RecommendationDataset(train_data),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        RecommendationDataset(val_data),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = TwoTowerRecommender(
        num_users=mappings["num_users"],
        num_movies=mappings["num_movies"],
        embedding_dim=64,
        hidden_dim=128
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    best_val_loss = float("inf")
    history = []

    print("\nStarting improved Two-Tower training...")
    print("Training examples:", len(train_data))
    print("Validation examples:", len(val_data))

    for epoch in range(EPOCHS):
        model.train()
        train_total = 0

        for users, movies, labels in train_loader:
            users = users.to(DEVICE)
            movies = movies.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(users, movies)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            train_total += loss.item() * len(labels)

        train_loss = train_total / len(train_data)

        model.eval()
        val_total = 0

        with torch.no_grad():
            for users, movies, labels in val_loader:
                users = users.to(DEVICE)
                movies = movies.to(DEVICE)
                labels = labels.to(DEVICE)

                logits = model(users, movies)
                loss = criterion(logits, labels)

                val_total += loss.item() * len(labels)

        val_loss = val_total / len(val_data)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_users": mappings["num_users"],
                    "num_movies": mappings["num_movies"],
                    "embedding_dim": 64,
                    "hidden_dim": 128
                },
                "models/two_tower_model.pth"
            )

    pd.DataFrame(history).to_csv(
        "outputs/training_history.csv",
        index=False
    )

    print("\nImproved training completed!")
    print("Best validation loss:", round(best_val_loss, 4))
    print("Model saved successfully.")


if __name__ == "__main__":
    main()
