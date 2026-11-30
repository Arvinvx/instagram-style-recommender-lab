import pandas as pd
import torch.nn as nn
import torch.optim as optim

from training.dataset import InteractionDataset, df
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from models.two_tower import TwoTower
from simulation.storage import load_users, load_posts


users = load_users()
num_users = len(users)

posts = load_posts()
num_posts = len(posts)

criterion = nn.MSELoss()

dataset = InteractionDataset(df)

train_dataset, val_dataset = random_split(dataset, [0.8, 0.2])  

loader_train = DataLoader(train_dataset, batch_size=256, shuffle=True) # shuffle randomizes the order of the data points in each epoch, which can help improve model generalization and prevent overfitting.
loader_val = DataLoader(val_dataset, batch_size=256, shuffle=False)  # Because the model doesn't learn during validation so shuffle is not necessary.

model = TwoTower(num_users, num_posts, 32)

optimizer = optim.Adam(model.parameters(), lr=0.001) # Adam uses the history of gradients to decide how far and in which direction to update each weight. (its like sgd but better)
# model.parameters() gives the optimizer all the trainable weights inside our model. We're essentially telling Adam: These are the weights you're responsible for updating.