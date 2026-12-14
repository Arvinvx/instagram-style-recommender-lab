# Recommendation System

A recommendation system trained on **synthetic user interactions** to build personalized, social-media-style feeds.

![The re-ranker moves photography from fourth to third for user 935 while user 11's top five stay in the same order.](assets/two-feeds.gif)

*In this run, synthetic users 935 and 11 shared 24 of their 500 candidate posts. No post appeared in both users' top five.*

## Introduction

Since real-world interaction data from large social media platforms is unavailable for this project, the system generates synthetic users, posts, and interactions to create its own training dataset.

Two trained machine learning models work together to retrieve relevant content and predict user engagement. A re-ranking mechanism then adjusts the feed to improve content diversity.

This is an independent experimental recommendation system, not Instagram's proprietary algorithm.

## How It Works

### 1. Synthetic Data Generation

The simulator creates users with different interests, curiosity, and patience, along with posts that vary in topic, quality, and duration.

It records nine signals in `data/interactions.csv` for training: watch time, like, share, replay, follow, save, comment, skip, and “see less.”

### 2. Two-Tower Retrieval

The model learns a **32-dimensional embedding** for each user and post from past interactions. FAISS compares these embeddings by dot product to retrieve the **top 500 candidates from 20,000 posts** for each user.

### 3. Ranking Model

The ranking model combines its own user and post embeddings into a 64-dimensional vector. A linear layer predicts watch time and eight binary interactions.

Training uses **mean squared error** for watch time, **binary cross-entropy with logits** for the other interactions, and **AdamW** to update the model parameters.

### 4. Engagement Scoring

The system divides predicted watch time by post duration and applies sigmoid to the eight binary predictions. It then sorts candidates by a weighted score. Likes and shares raise the score, while skips and “see less” lower it.

### 5. Re-ranking

If a third consecutive post would repeat the same topic, the system brings forward the next post on a different topic, when available. The displaced post stays in the feed.

### 6. Behavior Simulation

The simulator can generate responses to the resulting feed for controlled experiments on engagement, relevance, and topic diversity.

## Results

### Ranking Model Evaluation

| Metric | Result |
| --- | ---: |
| Baseline watch-time MSE | 65.02 |
| Ranking model validation MSE | 15.03 |
| Watch-time MSE reduction | **76.9%** |
| Binary interaction validation loss | 0.2106 |

The ranking model achieved a 76.9% reduction in watch-time prediction error compared with a constant-average baseline.

### Simulator Verification

The behavior simulator successfully completed **1,000 sampled interaction tests**, verifying relevance bounds, watch-time bounds, and interaction output length.

The end-to-end feed is shown in the demo above. Aggregate recommendation and diversity results are not included here.

## Installation and Usage

Run all commands from the repository root.

### Clone the Repository

```bash
git clone https://github.com/Arvinvx/instagram-style-recommender-lab.git
cd instagram-style-recommender-lab
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Generate Synthetic Data

Generate and save synthetic users and posts:

```bash
python -m tests.test_storage
```

Generate the interaction training dataset:

```bash
python -m training.generate_data
```

These commands overwrite existing generated datasets.

### Train the Retrieval Model

```bash
python -m training.train_retrieval
```

### Train the Ranking Model

```bash
python -m training.ranking_model
```

Training saves the learned model parameters in `models/weights/`.

Retraining is unnecessary if you already have the trained weights and the matching generated users and posts. Running the training scripts overwrites the corresponding saved weights.

### Evaluate Retrieval

```bash
python -m evaluation.retrieval_evaluation
```

### Test the Behavior Simulator

```bash
python -m tests.test_simulation
```

### Run the Recommendation System

```bash
python main.py
```

The end-to-end pipeline runs retrieval, ranking, and re-ranking, then prints the first 20 recommendations for synthetic user 11.

## Project Structure

```text
instagram-style-recommender-lab/
├── data/
│   ├── interactions.csv         # Synthetic training interactions
│   ├── posts.json               # Generated posts
│   └── users.json               # Generated users
│
├── models/
│   ├── two_tower.py             # Retrieval model architecture
│   └── weights/
│       ├── two_tower.pth        # Trained retrieval weights
│       ├── model.pth            # Trained ranking network weights
│       ├── user_embedding.pth   # Ranking user embeddings
│       └── post_embedding.pth   # Ranking post embeddings
│
├── training/
│   ├── dataset.py               # PyTorch interaction dataset
│   ├── generate_data.py         # Synthetic interaction generation
│   ├── train_retrieval.py       # Two-tower model training
│   └── ranking_model.py         # Ranking model training
│
├── recommendation/
│   ├── retrieval.py             # FAISS candidate retrieval
│   ├── ranking.py               # Engagement prediction and scoring
│   └── re_ranking.py            # Topic diversity rules
│
├── evaluation/
│   └── retrieval_evaluation.py  # Retrieval performance evaluation
│
├── simulation/
│   ├── __init__.py
│   ├── behavior.py              # User behavior simulation
│   ├── posts.py                 # Synthetic post generation
│   ├── storage.py               # JSON persistence
│   └── users.py                 # Synthetic user generation
│
├── tests/
│   ├── __init__.py
│   ├── test_simulation.py       # Behavior simulator verification
│   └── test_storage.py          # Dataset persistence verification
│
├── requirements.txt            # Python dependencies
├── .gitignore                   # Git exclusions
├── README.md                    # Project documentation
└── main.py                      # Recommendation pipeline entry point
```