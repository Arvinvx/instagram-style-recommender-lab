import torch
import torch.nn as nn

from simulation.storage import load_users, load_posts

users = load_users()  
post = load_posts()  

network = nn.Linear(64, 9)

embedding_dim = 32
user_embedding = nn.Embedding(len(users), embedding_dim) 
post_embedding = nn.Embedding(len(post), embedding_dim)

network.load_state_dict(torch.load("model.pth"))
users.embedding.load_state_dict(torch.load("user_embedding.pth"))
post.embedding.load_state_dict(torch.load("post_embedding.pth"))


network.eval() # evaluate mode

