# 🎬 Two-Tower Movie Recommendation System

A Deep Learning-powered movie recommendation system built using **PyTorch, the Two-Tower Neural Network architecture, and the MovieLens 1M dataset**.

The system learns user and movie representations to generate personalized Top-10 movie recommendations. It also includes a popularity-based baseline, model evaluation, a Streamlit dashboard, and a basic new-user recommendation experience.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-MovieLens%201M-green)](https://grouplens.org/datasets/movielens/1m/)

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Why This Project?](#-why-this-project)
3. [How It Works](#-how-it-works)
4. [System Architecture](#-system-architecture)
5. [Key Features](#-key-features)
6. [Dataset](#-dataset)
7. [Technologies Used](#-technologies-used)
8. [Project Structure](#-project-structure)
9. [Installation and Setup](#-installation-and-setup)
10. [Run the Project](#-run-the-project)
11. [Model Evaluation](#-model-evaluation)
12. [Understanding the Metrics](#-understanding-the-metrics)
13. [Real-World Applications](#-real-world-applications)
14. [Limitations](#-limitations)
15. [Future Improvements](#-future-improvements)
16. [Contributing](#-contributing)
17. [License](#-license)

---

## 🎯 Project Overview

Online platforms offer thousands of movies. Finding relevant movies from such a large catalog can be difficult.

This project addresses that problem using a **Two-Tower Deep Learning Recommendation Model**.

The model learns:
- User representations based on historical interactions.
- Movie representations based on learned movie embeddings.
- Similarity between users and movies.
- Personalized rankings for recommending relevant movies.

The trained model generates Top-10 recommendations for a selected user while excluding movies already watched in the training data.

A Streamlit dashboard provides an interactive interface to explore model performance, recommendations, and movies.

## 💡 Why This Project?

Traditional recommendation approaches often rely on popularity or simple similarity calculations.

A Two-Tower architecture provides a learnable way to represent users and items in a shared embedding space.

This project demonstrates important concepts used in modern recommendation systems:

- User and item embeddings
- Neural network representation learning
- Negative sampling
- Binary classification objective
- Candidate scoring and ranking
- Offline recommendation evaluation
- Cold-start fallback strategies

## ⚙️ How It Works

The project follows this pipeline:

**1. Data Collection**

The MovieLens 1M dataset provides movie ratings, movie information, and user information.

**2. Data Preprocessing**

- Loads ratings, users, and movies.
- Splits interactions chronologically for each user.
- Creates user and movie ID mappings from training data.
- Converts ratings into binary interaction labels.
- Prepares training and testing datasets.
- Identifies movies not represented in the training mappings.

**3. Negative Sampling**

The training process uses:
- Positive interactions: movies rated 4 or 5.
- Negative samples: randomly sampled movies not rated by the user in the training data.

Unobserved interactions are treated as negative training examples for this objective; they are not necessarily explicit dislikes.

**4. Two-Tower Model Training**

The user tower learns user embeddings, and the movie tower learns movie embeddings.

The model trains using PyTorch and a binary classification objective.

**5. Recommendation Generation**

The model scores candidate movies for a user. Movies already present in the user's training interactions are excluded, and the highest-scoring candidates are returned.

**6. Model Evaluation**

The Two-Tower model is compared against a popularity-based recommendation baseline using Precision@10, Recall@10, and NDCG@10.

**7. Dashboard**

The Streamlit application presents model results and recommendation experiences.

## 🧠 System Architecture

```mermaid
flowchart TD
    A[MovieLens 1M Dataset] --> B[Data Preprocessing]
    B --> C[Train and Test Split]
    C --> D[Positive Interactions]
    D --> E[Negative Sampling]
    E --> F[Two-Tower Neural Network]
    F --> G[User Tower]
    F --> H[Movie Tower]
    G --> I[User Embeddings]
    H --> J[Movie Embeddings]
    I --> K[Similarity Scoring]
    J --> K
    K --> L[Top-10 Recommendations]
    L --> M[Streamlit Dashboard]
    F --> N[Model Evaluation]
    N --> O[Popularity Baseline Comparison]
```

### Two-Tower Model

**User Tower**

Takes a mapped user ID and learns a dense user representation through an embedding layer and neural network layers.

**Movie Tower**

Takes a mapped movie ID and learns a dense movie representation through an embedding layer and neural network layers.

**Scoring**

The two tower outputs are L2-normalized and compared using dot-product similarity. Learned bias terms and a global bias are also included in the prediction score.

The model is trained to distinguish positive interactions from sampled negative interactions.

## ✨ Key Features

### 1. Personalized Recommendations
Generates Top-10 movie recommendations for an existing user.

### 2. Two-Tower Deep Learning Architecture
Learns user and movie embeddings using PyTorch.

### 3. Negative Sampling
Creates sampled negative training examples to train the recommendation model.

### 4. Popularity-Based Baseline
Provides a baseline for comparing personalized recommendations with popular movies.

### 5. Model Evaluation
Measures ranking performance using:
- Precision@10
- Recall@10
- NDCG@10

### 6. New User Experience
Provides a basic genre-preference and popularity-based fallback for users without a trained user embedding.

### 7. Interactive Dashboard
Built with Streamlit and Plotly for exploring recommendations and evaluation results.

### 8. Movie Explorer
Allows users to explore the available movie catalog.

## 📊 Dataset

This project uses the **MovieLens 1M dataset**, published by GroupLens Research.

Dataset source:

https://grouplens.org/datasets/movielens/1m/

Direct download:

https://files.grouplens.org/datasets/movielens/ml-1m.zip

### Dataset Information

| Information | Value |
|---|---:|
| Ratings | 1,000,209 |
| Movies | 3,883 |
| Users | 6,040 |
| Training interactions | 797,758 |
| Testing interactions | 202,451 |

The dataset contains:
- `ratings.dat` — user movie ratings and timestamps
- `movies.dat` — movie titles and genres
- `users.dat` — user demographic information

The dataset is not included in this repository. Download it separately and follow the setup instructions below.

Please follow the dataset provider's terms of use.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep Learning model |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Data and evaluation utilities |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Streamlit | Interactive web dashboard |
| tqdm | Progress tracking |

## 📁 Project Structure

```text
two-tower-movie-recommendation-system/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── ml-1m/              # Download separately
│   └── processed/         # Generated by preprocessing
│
├── src/
│   ├── preprocess.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── two_tower_model.pth
│
└── outputs/
    ├── model_comparison.csv
    ├── training_history.csv
    └── top10_recommendations.csv

```
## 🖥️ Dashboard Screenshots

### 1. Dashboard Overview
![Dashboard Overview]- screeshorts/dashboard_overview.png

### 2. Personalized Recommendations
![Recommendations]- screeshorts/recommendations.png

### 3. New User Experience
![New User Experience]- screeshorts/new_user.png

### 4. Movie Explorer
![Movie Explorer]- screeshorts/movie_explorer.png

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or later recommended
- Git
- VS Code or another Python editor
- Internet connection for downloading the dataset and dependencies

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd two-tower-movie-recommendation-system
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the actual repository URL.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
venv\Scripts\activate
```

Activate on macOS/Linux:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

For CPU-only installations, install the appropriate PyTorch CPU build if your environment requires it. Refer to the official PyTorch installation guide:

https://pytorch.org/get-started/locally/

### Step 4: Download the Dataset

Download the MovieLens 1M ZIP file:

https://files.grouplens.org/datasets/movielens/ml-1m.zip

Extract it and place the `ml-1m` folder inside the project's `data` folder.

Expected structure:

```text
data/
└── ml-1m/
    ├── ratings.dat
    ├── movies.dat
    └── users.dat
```

### Step 5: Preprocess the Dataset

```bash
python src/preprocess.py
```

This generates the processed CSV files and ID mappings required by the model.

### Step 6: Train the Model (Optional)

A trained checkpoint is included in the repository.

To train the model again using the downloaded dataset:

```bash
python src/train.py
```

The training process saves the model checkpoint and training history.

### Step 7: Evaluate the Model

```bash
python src/evaluate.py
```

This evaluates the model and compares it with the popularity baseline.

### Step 8: Generate Recommendations

```bash
python src/predict.py
```

Follow the terminal prompt to enter a MovieLens user ID.

### Step 9: Launch the Dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

http://localhost:8501

**Important:** The dashboard requires the processed data files and the compatible model checkpoint. Run preprocessing first. If you retrain the model, use the newly generated checkpoint with its corresponding mappings.

## 📈 Model Evaluation

The following results were obtained from the project's evaluation run.

| Metric | Two-Tower Model | Popularity Baseline |
|---|---:|---:|
| Precision@10 | 0.0901 | 0.0827 |
| Recall@10 | 0.0600 | 0.0479 |
| NDCG@10 | 0.1041 | 0.0934 |

The Two-Tower model outperformed the popularity baseline on all three reported metrics in this evaluation.

These values represent this project's particular data split and evaluation procedure. They should not be interpreted as universal performance guarantees.

## 📚 Understanding the Metrics

**Precision@10**

Measures the proportion of the top 10 recommended movies that are relevant.

**Recall@10**

Measures how many of the relevant test movies are retrieved in the top 10 recommendations.

**NDCG@10**

Measures ranking quality, giving higher importance to relevant movies appearing near the top of the recommendation list.

## 🌍 Real-World Applications

Two-Tower recommendation architectures are useful in systems where users need to discover relevant items from large catalogs.

Potential application areas include:

| Industry | Example |
|---|---|
| Entertainment | Movie and music recommendations |
| E-commerce | Product discovery |
| Education | Course recommendations |
| News | Personalized article feeds |
| Food delivery | Restaurant and dish discovery |
| Travel | Hotel and destination recommendations |

A production recommendation platform would typically require additional components such as large-scale candidate retrieval, ranking, user-event pipelines, online evaluation, monitoring, and infrastructure.

This project demonstrates core recommendation concepts on a smaller research dataset; it is not a production-scale platform.

## ⚠️ Limitations

- The model uses user ID and movie ID embeddings.
- New-user recommendations use a basic genre and popularity-based fallback rather than a learned cold-start user representation.
- Unseen movies do not have learned ID embeddings; full new-movie cold-start support is not implemented.
- Negative samples are unobserved interactions, not confirmed dislikes.
- Evaluation covers mapped users and movies and does not represent every cold-start case.
- The reported metrics are offline ranking metrics and do not establish real-world user satisfaction.
- The project has been developed and tested in a local environment; deployment and production-scale performance are not established.

## 🔮 Future Improvements

Possible extensions include:

- Content-based movie representations using genres, descriptions, and metadata.
- Better cold-start handling for new users and movies.
- Hybrid recommendation models combining collaborative and content-based signals.
- More robust temporal validation and ranking evaluation.
- Hyperparameter tuning and embedding dimension experiments.
- Larger-scale candidate retrieval and ranking.
- User feedback and interaction tracking.
- Model serving through an API.
- Cloud deployment and monitoring.
- A/B testing with real user feedback.

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Submit a pull request with a clear description.

## 📄 License

A license has not yet been selected for this repository. Add an appropriate `LICENSE` file before granting others explicit permission to reuse or distribute your code.

---

**Built with Python, PyTorch, and Streamlit.**

If you find this project useful, consider giving the repository a ⭐.
