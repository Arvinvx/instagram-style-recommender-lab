import numpy as np
import pandas as pd

from simulation.storage import load_users, load_posts
from simulation.behavior import simulate_interaction

users = load_users()
posts = load_posts()

for user in users:
    selected_posts = np.random.choice(posts, size=200, replace=False)
    for post in selected_posts:
        interaction = simulate_interaction(user, post)