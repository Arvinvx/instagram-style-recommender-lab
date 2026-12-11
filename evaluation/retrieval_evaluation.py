import numpy as np
import torch
import torch.nn as nn
from recommendation.retrieval import scores, indices
from simulation.storage import load_users, load_posts
from simulation.behavior import simulate_interaction

## this file is used to evaluate the retrieval mode.

users = load_users() # user is a object
posts = load_posts()
loss = nn.MSELoss()


for user in users: # we loop into each user and get the scores and indices for that user
    u = user.unique_id # getting the id from the user object
    predicted = list(zip(scores[u], indices[u])) # pairing the scores and indices for that user
    average_loss = 0  # this is here so each user averege loss gets printed out.
    for post in predicted:
        p = post[1] # 1 is post id 0 is score | gets the post id 
        P_score = post[0] 
        real_answer = simulate_interaction(users[u] , posts[p]) # simulate the interaction for that user and post
        watch_fractions = real_answer["watch_time"] / posts[p].duration  # posts[p].duration is the duration of the post.

        engagement_scores = (    
            0.40 * watch_fractions
            + 0.30 * real_answer["share"]
            + 0.25 * real_answer["like"]
            + 0.15 * real_answer["replay"]
            + 0.15 * real_answer["follow"]
            + 0.10 * real_answer["save"]
            + 0.05 * real_answer["comment"]
            - 0.15 * real_answer["skip"]
            - 0.40 * real_answer["see_less"]
            )

        P_score = torch.tensor(P_score, dtype=torch.float32) # convert to tensor
        engagement_scores = torch.tensor(engagement_scores, dtype=torch.float32) # convert to tensor
        # nn.MSELoss() expects tensors. So we convert the scores to tensors before passing them to the loss function.
        loss_value = loss(P_score, engagement_scores) 

        average_loss += loss_value.item()

    averge_loss = average_loss / len(predicted) 
    print(f"Average Loss: {averge_loss}")
