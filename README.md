# Instagram Style Recommender Lab

An independent research project for building and studying an Instagram-style recommendation system. It uses synthetic users, posts, and interactions to create a controlled environment for training and evaluating future models. This is **not** Instagram's proprietary algorithm.

## Current status: Phase 1

The implemented simulator generates 1,000 users with topic interests, curiosity, and patience, and 20,000 posts with topics, quality, duration, creators, and publish times. It models relevance, watch time, likes, skips, shares, replays, comments, saves, “see less,” and follows. A script checks 1,000 sampled interactions.

Data persistence is in progress. Saving users and posts is implemented; loading users has been started, and loading posts is still a placeholder. Synthetic training data generation is also planned. No neural networks, FAISS retrieval, or ranking models are implemented yet.

## Run the current simulation check

Use Python 3.12 or another compatible Python version:

```bash
python -m pip install -r requirements.txt
python -m tests.test_simulation
```

The modules currently generate users and posts when imported. The check samples 1,000 interactions and prints average watch fractions for high and low relevance groups.

## Research roadmap

1. Complete persistence and generate synthetic training examples.
2. Build Two-Tower retrieval and FAISS indexing.
3. Add early ranking, multi-task late ranking, value modeling, and re-ranking.
4. Add data collection, retraining, and recommendation feedback loops.
5. Study evolving preferences, exploration, and filter bubbles.

The planned model stack includes PyTorch, Pandas, and FAISS. Those packages are not required for the current Phase 1 code.

## History

The early commits were reconstructed in timestamp order from VS Code Local History snapshots. Each commit records a saved file version, not an original Git commit. The final source capture and documentation commits were added during repository preparation.
