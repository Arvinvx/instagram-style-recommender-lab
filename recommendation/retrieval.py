import numpy as np
import torch
import faiss

from models.two_tower import TwoTower


### Model importing ###

model = TwoTower(num_users=5000, num_posts=20000, embedding_dim=32) # Creates a new model with random weights.
weights = torch.load("models/weights/two_tower.pth") # Reads the previously trained weights.
model.load_state_dict(weights)   # Replaces the random weights with the trained weights. 

post_embeddings = model.post_embedding.weight.detach().numpy() # Gets the post embeddings from the model and converts them to a numpy array.
user_embeddings = model.user_embedding.weight.detach().numpy() # Gets the user embeddings from the model and converts them to a numpy array.

index = faiss.IndexFlatIP(32) # Creates a new FAISS index told it 32 so FAISS identifies them by their row positions.
index.add(post_embeddings) # Adds the post embeddings to the index for similarity search.


scores, indices = index.search(user_embeddings, 500) # scores: How well each post matches the user. indices: Which posts matched the user.
print("Scores shape:", scores.shape)
print("Indices shape:", indices.shape)

# .detach() — Disconnects the tensor from PyTorch's gradient tracking because we're not training anymore.
