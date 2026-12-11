# Recommendation System

A recommendation system trained on **synthetic user interactions** to build personalized, social-media-style feeds.

## Introduction

Since real-world interaction data from large social media platforms is unavailable for this project, the system generates synthetic users, posts, and interactions to create its own training dataset.

Two trained machine learning models work together to retrieve relevant content and predict user engagement. A re-ranking mechanism then adjusts the feed to improve content diversity.

This is an independent experimental recommendation system, not Instagram's proprietary algorithm.

## How It Works

### 1. Synthetic Data Generation

The simulator generates users with topic interests, curiosity, and patience, alongside posts with topics, quality scores, durations, and other attributes.

The behavior simulator calculates relevance and simulates nine user interactions:

- Watch time
- Like
- Share
- Replay
- Follow
- Save
- Comment
- Skip
- See less

These interactions are stored in `data/interactions.csv` and used for model training.

### 2. Two-Tower Retrieval

The retrieval model learns a **32-dimensional embedding** for each user and post from historical interactions.

A dot product between the user and post embeddings estimates their relevance.

During inference, FAISS performs vector similarity search to retrieve the **500 highest-scoring candidate posts out of 20,000 available posts**.

### 3. Ranking Model

The ranking model receives a user ID and the retrieved post IDs.

It combines separately learned 32-dimensional user and post embeddings into a 64-dimensional input vector. A linear layer then predicts nine user interaction outcomes.

The model is trained using:

- **Mean Squared Error (MSE):** Watch-time prediction.
- **Binary Cross-Entropy with Logits (BCE):** Binary interaction prediction.
- **AdamW:** Model parameter optimization.

### 4. Engagement Scoring

The ranking system converts binary predictions into probabilities using sigmoid and combines the predicted interactions into a weighted engagement score.

Each interaction has a manually assigned importance weight. Positive interactions increase the score, while negative interactions such as skipping and selecting "see less" reduce it.

Candidate posts are then sorted according to their engagement scores.

### 5. Re-ranking

The re-ranking mechanism improves topic diversity by attempting to prevent more than two consecutive posts about the same topic.

When a different-topic post is available, repeated-topic posts are postponed rather than removed.

### 6. Behavior Simulation

After feed generation, the behavior simulator can generate user responses to recommended posts.

This enables controlled experiments on engagement, relevance, and content diversity.

## Architecture

```mermaid
flowchart TD
    subgraph Training[Model Training]
        A[Synthetic Users and Posts] --> B[Behavior Simulator]
        B --> C[Interaction Dataset]
        C --> D[Two-Tower Training]
        C --> E[Ranking Training]
        D --> F[(Trained Retrieval Weights)]
        E --> G[(Trained Ranking Weights)]
    end

    subgraph Inference[Recommendation Pipeline]
        U[User ID] --> H[FAISS Retrieval]
        F --> H
        H --> I[500 Candidate Posts]
        I --> J[Ranking Model]
        U --> J
        G --> J
        J --> K[Engagement Predictions]
        K --> L[Weighted Scores]
        L --> M[Sort by Score]
        M --> N[Re-ranking]
        N --> O[Personalized Feed]
        O --> P[Simulated User Interactions]
    end
```

Model training and recommendation inference are separate processes. Training learns user embeddings, post embeddings, and model parameters, which are saved and reused during inference.

When generating recommendations, the user ID identifies the corresponding learned user embedding. FAISS compares this embedding against the available post embeddings to retrieve candidates. The ranking model then predicts engagement for those candidates.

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

End-to-end recommendation and diversity experiment results will be documented after integration.

## Tech Stack

**Python · PyTorch · FAISS · NumPy · Pandas**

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

Retraining is unnecessary if compatible trained weights already exist. Running the training scripts overwrites the corresponding saved weights.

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

The end-to-end recommendation pipeline is currently being integrated.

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