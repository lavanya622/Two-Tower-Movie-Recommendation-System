
import torch
import torch.nn as nn
import torch.nn.functional as F

class TwoTowerRecommender(nn.Module):
    def __init__(
        self,
        num_users,
        num_movies,
        embedding_dim=64,
        hidden_dim=128
    ):
        super().__init__()

        # User Tower
        self.user_embedding = nn.Embedding(
            num_users, embedding_dim
        )

        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

        # Movie Tower
        self.movie_embedding = nn.Embedding(
            num_movies, embedding_dim
        )

        self.movie_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)

        self.global_bias = nn.Parameter(torch.zeros(1))

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.normal_(self.user_embedding.weight, std=0.05)
        nn.init.normal_(self.movie_embedding.weight, std=0.05)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

    def encode_users(self, user_ids):
        embeddings = self.user_embedding(user_ids)
        return F.normalize(self.user_tower(embeddings), dim=-1)

    def encode_movies(self, movie_ids):
        embeddings = self.movie_embedding(movie_ids)
        return F.normalize(self.movie_tower(embeddings), dim=-1)

    def forward(self, user_ids, movie_ids):
        user_vectors = self.encode_users(user_ids)
        movie_vectors = self.encode_movies(movie_ids)

        similarity = (user_vectors * movie_vectors).sum(dim=-1)

        user_bias = self.user_bias(user_ids).squeeze(-1)
        movie_bias = self.movie_bias(movie_ids).squeeze(-1)

        logits = (
            similarity * 10
            + user_bias
            + movie_bias
            + self.global_bias
        )

        return logits