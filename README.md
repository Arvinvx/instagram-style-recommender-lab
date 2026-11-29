# Instagram Style Recommender Lab

An independent research project for building and studying an Instagram-style recommendation system. It uses synthetic users, posts, and interactions to create a controlled environment for training and evaluating future models. This is **not** Instagram's proprietary algorithm.

## Current status: Phase 1

The implemented simulator generates 1,000 users with topic interests, curiosity, and patience, and 20,000 posts with topics, quality, duration, creators, and publish times. It models relevance, watch time, likes, skips, shares, replays, comments, saves, “see less,” and follows. A script checks 1,000 sampled interactions.

User and post JSON persistence now has save/load round-trip checks. The training pipeline generates 200,000 synthetic user/post interactions and writes them to `data/interactions.csv`. A PyTorch `InteractionDataset` computes an engagement score and exposes IDs and scores for future model training. No neural networks, FAISS retrieval, or ranking models are implemented yet.

## Run the Phase 1 pipeline

Use Python 3.12 or another compatible Python version:

```bash
python -m pip install -r requirements.txt
python -m tests.test_simulation
python -m tests.test_storage
python -m training.generate_data
python -m training.dataset
```

Run these commands from the repository root in the shown order. The modules currently generate users and posts when imported. The simulation check samples 1,000 interactions; the storage check creates `data/users.json` and `data/posts.json`, which the training script reads. Generated data is ignored by Git.

## Research roadmap

1. Build Two-Tower retrieval and FAISS indexing.
2. Add early ranking, multi-task late ranking, value modeling, and re-ranking.
3. Add data collection, retraining, and recommendation feedback loops.
4. Study evolving preferences, exploration, and filter bubbles.

PyTorch and Pandas are used by the current data pipeline. FAISS is planned for retrieval.

## History

The early commits were reconstructed in timestamp order from VS Code Local History snapshots. Each commit records a saved file version, not an original Git commit. The final source capture and documentation commits were added during repository preparation.
