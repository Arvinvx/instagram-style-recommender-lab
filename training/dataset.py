import pandas as pd
import torch
from torch.utils.data import Dataset

from simulation.storage import load_posts

df = pd.read_csv("data/interactions.csv")
posts = load_posts()


post.duration = posts[df['post_id']].duration