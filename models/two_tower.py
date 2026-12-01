import torch
import torch.nn as nn
import pandas as pd

from simulation.storage import load_users


users = load_users()
num_users = len(users)


num_embeddings = num_users  # Example: 1000 number of unique IDs (how many ids we got )
embedding_dim = 32  # Example: size of each embedding vector (How many embeddings we want to learn for each ID)


table = nn.Embedding(num_embeddings, embedding_dim) 


class TwoTower(nn.Module):
    def __init__(self, num_users, num_posts, embedding_dim):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.post_embedding = nn.Embedding(num_posts, embedding_dim)

    def forward(self, user_id, post_id): # calculates their dot product, and returns the predicted engagement score.
        user_vector = self.user_embedding(user_id)
        post_vector = self.post_embedding(post_id)
        result = torch.mul(user_vector, post_vector) # we mulitply the vecotrs of each user and post
        dot = torch.sum(result, dim=-1) # we add all the values of the vector to get a single value
        return dot 

if __name__ == "__main__":
    model = TwoTower(1000, 20000, 32) # Pytorch automactilly calls forward because of the __call__ method of nn.Module

    user_id = torch.tensor(0)
    post_id = torch.tensor(10)

    print(model(user_id, post_id))