import numpy as np
import pandas as pd

from simulation.storage import load_users, load_posts
from simulation.behavior import simulate_interaction

users = load_users()
posts = load_posts()

for i in users:
    np.random.choice(posts, size=200, replace=False)