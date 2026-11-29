import pandas as pd
import torch
from torch.utils.data import Dataset

from simulation.storage import load_posts

df = pd.read_csv("data/interactions.csv")
posts = load_posts()

durations = {}
for post in posts:
    durations[post.unique_id] = post.duration

watch_fractions = df["watch_time"] / df["post_id"].map(durations)

F = 0.40 * watch_fractions + 0.30 * df["share"] + 0.25 * df["like"]