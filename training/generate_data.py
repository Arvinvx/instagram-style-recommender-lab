import numpy as np
import pandas as pd

from simulation.storage import load_users, load_posts
from simulation.behavior import simulate_interaction

users = load_users()
posts = load_posts()

records = []

for user in users: # Outer loop: Goes through each of the 1,000 users.
    selected_posts = np.random.choice(posts, size=200, replace=False)

    for post in selected_posts: # Inner loop: Goes through the 200 selected posts for that user.
        interaction = simulate_interaction(user, post)  
        
        record = {
        "user_id": user.unique_id,
        "post_id": post.unique_id,
        **interaction # adds interaction stuff
        }

        records.append(record)
        
df = pd.DataFrame(records)
df.to_csv("data/interactions.csv", index=False)


print(df.shape)
print(df.isnull().sum())
print(df.duplicated(subset=["user_id", "post_id"]).sum())   