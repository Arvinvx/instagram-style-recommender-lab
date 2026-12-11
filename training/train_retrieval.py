import pandas as pd
import torch.nn as nn
import torch.optim as optim
import torch

from training.dataset import InteractionDataset, df
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from models.two_tower import TwoTower
from simulation.storage import load_users, load_posts


users = load_users()
posts = load_posts()

num_users = len(users)
num_posts = len(posts)

embedding_dim = 32
generator = torch.Generator().manual_seed(42)

dataset = InteractionDataset(df)   
train_set, val_set,  = random_split(
    dataset, [0.8, 0.2], generator=generator
)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
validate_loader = DataLoader(val_set, batch_size=64, shuffle=False)

model = TwoTower(num_users, num_posts, embedding_dim) 
loss = nn.MSELoss()
adam = optim.Adam(model.parameters(), lr=0.001)

epochs = [] # stores the average loss after each complete epoch.

for epoch in range(7):
    average_loss = 0 
    model.train()
    for batch in train_loader:
        user_id = batch['user_id']
        post_id = batch['post_id']
        engagement_score = batch['engagement_score']
        predicted_score = model(user_id, post_id) # because of the __call__ method of nn.Module, this will call the forward method of the model its not connected to the variable model i mean it is but it is not the same as calling model.forward(user_id, post_id)
        loss_value = loss(predicted_score, engagement_score)

        print(f"Epoch {epoch+1}, Batch Loss: {loss_value.item()}") # we print the loss value of each batch
        adam.zero_grad()
        loss_value.backward()
        adam.step()
        average_loss += loss_value.item() # we add the loss value of each batch to the average loss

    equation_to_averege = average_loss / len(train_loader) # we divide the total loss by the number of batches to get the average loss
    epochs.append(equation_to_averege) 
    print(f"Epoch {epoch+1}: Average Loss = {equation_to_averege}")

    model.eval() # we set the model to evaluation mode so that it does not update the weights during validation

    with torch.no_grad(): # dont save the gradients during validation because we are not training the model during validation

        averge_val_loss = 0
        for batch in validate_loader:
            user_id = batch['user_id']
            post_id = batch['post_id']
            engagement_score = batch['engagement_score']
            predicted_score = model(user_id, post_id)
            loss_value = loss(predicted_score, engagement_score)
            print(f"Epoch {epoch+1}, Validation Batch Loss: {loss_value.item()}") # we print the loss value of each validation batch
            averge_val_loss += loss_value.item()

        average_val_loss = averge_val_loss / len(validate_loader) 
        print(f"Epoch {epoch+1}: Average Validation Loss = {average_val_loss}")


    torch.save(model.state_dict(), "models/weights/two_tower.pth")

# batch is part of the dataset 
# epoch is a complete pass through the entire dataset