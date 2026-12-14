# Instagram-Style Recommender Lab

An end-to-end recommendation system trained on synthetic interactions. It retrieves candidates, ranks them by predicted engagement, and reorders repeated topics to balance relevance and topic diversity. The re-ranker is designed to limit repetitive feeds without discarding candidates. This is an independent simulation, not an implementation of Instagram’s proprietary algorithm.

![Two synthetic feeds showing how topic re-ranking changes one user's top five while leaving the other unchanged.](assets/two-feeds.gif)

*In the recorded demo, synthetic users 935 and 11 shared 24 of their 500 retrieval candidates and none of their top-five posts. Re-ranking moved photography from fourth to third for user 935 and left user 11’s top five unchanged. This is a two-user illustration, not a measured improvement across users.*

## Architecture

| Stage | Implementation |
| --- | --- |
| Simulate interactions | 5,000 synthetic users and 20,000 posts across 20 topics. Training data samples 200 distinct posts per user without replacement and records watch time plus eight binary actions. |
| Retrieve | A PyTorch two-tower model learns separate 32-dimensional user and post embeddings. It fits their dot product to a weighted engagement target. CPU FAISS (`IndexFlatIP`) performs exact inner-product search and returns 500 candidates per user. |
| Rank | Independent 32-dimensional user and post embeddings feed a 64-to-9 linear head. Training uses MSE for watch time and binary cross-entropy with logits for the other eight actions, with AdamW. At inference, predicted watch time is divided by post duration and the binary logits are converted to probabilities. The weighted score rewards signals such as likes and shares and penalizes skips and “see less.” |
| Re-rank | If the next post would make three consecutive posts with the same primary topic, promote the first remaining post from a different topic, if one exists. No post is dropped; if no alternative exists, allow the repeat. |
| Serve | `generate_feed(user_id)` runs the ranking and re-ranking stages over that user’s retrieved candidates. `main.py` prints the first 20 post IDs and primary topics for user 11. |

**Stack:** Python, PyTorch, NumPy, pandas, and FAISS CPU.

## Evaluation

### Ranker validation

The ranker uses a seeded 80/20 split of interaction rows. The watch-time baseline predicts the mean watch time from the training split for every validation row. These are the logged results from the earlier ranker run documented in this repository:

| Validation metric | Reported result |
| --- | ---: |
| Watch-time MSE, constant baseline | 65.02 |
| Watch-time MSE, ranker | 15.03 |
| Relative reduction in watch-time MSE | 76.9% |
| Binary interaction loss (BCE with logits) | 0.2106 |

This measures prediction on held-out synthetic interaction rows. It does not measure cold-start performance or whether the final feed is better.

### End-to-end evaluation: 100-user sample

Evaluate the same 100 randomly selected synthetic users at three points in the pipeline: the order returned by retrieval, the order after scoring by the ranker, and the order after diversity re-ranking. For each user and stage, take the first 20 posts and compute:

- **Interest match rate:** Percentage of the top 20 posts whose primary topic is one of that user’s five highest-weight interests. Repeated posts on the same topic count individually toward this percentage.
- **Topic diversity:** Number of distinct primary topics among those 20 posts.

Average each metric across the 100 users separately for each stage. Using the same users and cutoff lets the comparison show whether the ranker changes interest alignment and whether re-ranking changes topic variety at the top of the feed. These are synthetic proxies: interest match is not observed engagement, and topic variety is not evidence of a long-term reduction in filter bubbles.

The repository does not currently report the aggregate results for this 100-user comparison. The two-user demo above is illustrative, not a substitute for those results.

### Other checks

- The retrieval evaluator re-simulates interactions for the retrieved candidates and reports each user’s mean squared error between the FAISS dot-product scores and simulated weighted engagement values. It is separate from the top-20 comparison.
- The simulator smoke test samples 1,000 user–post pairs and checks relevance bounds, watch-time bounds, and the nine-signal output.

### Engineering decisions, lessons, and limitations

Retrieval narrows the search to 500 candidates before the ranker predicts multiple engagement signals. Separating scoring from re-ranking makes the diversity rule easy to inspect without retraining. The rule can change ordering, but it cannot bring back a topic missing from retrieval, and preventing long runs is not the same as maximizing overall topic coverage. Measuring interest match and distinct topics separately makes that trade-off visible instead of treating either metric as a complete measure of feed quality.

The ranker is a single linear head over concatenated ID embeddings: its user contribution is constant across a given user’s candidates before duration normalization and the nonlinear scoring transforms. It does not explicitly learn user–post interactions in that head. All results are synthetic and should not be interpreted as real-user engagement.

## Run locally

Run the commands from the repository root.

```bash
git clone https://github.com/Arvinvx/instagram-style-recommender-lab.git
cd instagram-style-recommender-lab
python -m pip install -r requirements.txt
```

**With a matching data and checkpoint snapshot:** Put the saved `users.json` and `posts.json` under `data/` and their matching checkpoints under `models/weights/`, then run `python main.py`. The inference code expects 5,000 users and 20,000 posts. Checkpoints are tied to the generated ID-to-user and ID-to-post mappings. Newly generated data can have the same IDs and shapes while describing different users and posts, so do not pair it with old checkpoints.

**From a fresh clone without the original data:** Generate a new dataset and train both models. These commands can overwrite generated data and checkpoints; run them in a fresh checkout or back up an existing snapshot first.

```bash
python -c "from pathlib import Path; Path('data').mkdir(exist_ok=True)"
python -m tests.test_storage
python -m training.generate_data
python -m training.train_retrieval
python -m training.ranking_model
python main.py
```

Generation uses random draws, so this trains a new run rather than reproducing the exact GIF or logged metrics. These optional checks do not retrain the models:

```bash
python -m tests.test_simulation
python -m evaluation.retrieval_evaluation
```

The retrieval evaluator re-simulates up to 2.5 million candidate pairs with the default dataset, so it is not a quick smoke test.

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
│   └── retrieval_evaluation.py  # Per-user retrieval-score MSE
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
