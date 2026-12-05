import numpy as np
import torch

from recommendation.retrieval import scores, indices
from simulation.storage import load_users, load_posts
from simulation.behavior import simulate_interaction

## this file is used to evaluate the retrieval mode.

users = load_users() # user is a object
posts = load_posts()

for user in users: # we loop into each user and get the scores and indices for that user
    u = user.unique_id # getting the id from the user object
    predicted = list(zip(scores[u], indices[u])) # pairing the scores and indices for that user
    for post in predicted:
        p = post[1] # 1 is post id 0 is score
        real_answer = simulate_interaction(users[u] , posts[p]) # simulate the interaction for that user and post





