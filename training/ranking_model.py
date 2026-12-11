import torch
import torch.nn as nn
import pandas as pd
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader, random_split
from simulation.storage import load_users , load_posts
from torch.optim import AdamW


### import data ###

users = load_users() # python object
post = load_posts() # python object
data = pd.read_csv("data/interactions.csv")

input = data[['user_id', 'post_id']].values
output = data[['watch_time', 'like' , 'share' , 'replay' , 'follow' , 'save' , 'comment' , 'skip' , 'see_less']].values.astype("float32")


input_tensor = torch.tensor(input, dtype=torch.int64)
output_tensor = torch.tensor(output, dtype=torch.float32)

dataset = TensorDataset(input_tensor, output_tensor) # This ensures that when you split or shuffle your dataset, the inputs and their correct targets stay connected.
embedding_dim = 32 

user_embedding = nn.Embedding(len(users), embedding_dim) 
post_embedding = nn.Embedding(len(post), embedding_dim)


#### DataLoader/Split data part ###

generator = torch.Generator().manual_seed(42)
train_data, eval_data = random_split(dataset, [0.8, 0.2], generator=generator) # keeps the same training and validation split every time
dataloader = DataLoader(train_data, batch_size=32, shuffle=True)

total_avarage_watch_time = 0

for batch in dataloader:
    values = batch[1][:, 0]
    total_avarage_watch_time += values.sum().item() # sum instead of mean because it has batch size of 32 and we want the total watch time for the whole dataset, not just the average for each batch
    # sum just add all the values togehter
    
total_interactions = len(train_data) # total number of interactions in the training dataset
average_watch_time = total_avarage_watch_time / total_interactions # average watch time per




### Model part ###

model = nn.Linear(64, 9)
loss = nn.MSELoss()
binary_loss = nn.BCEWithLogitsLoss()
optimizer = AdamW(list(model.parameters()) + list(user_embedding.parameters()) + list(post_embedding.parameters()), lr=0.001) 
# We use + to combine the three parameter lists into one list. We're giving AdamW all the trainable parameters in one list so it can update them all. You're combining the list, not the actual weights.


for epoch in range(7):
    average_loss = 0 # so we can calculate the average loss for the epoch
    watch_time_loss1 = 0
    other_losses1 = 0
    for batch in dataloader:
        user_vector = user_embedding(batch[0][:, 0])
        post_vector = post_embedding(batch[0][:, 1])
        combined = torch.cat((user_vector , post_vector), dim=1)
        predictions = model(combined)
        watch_time_loss = loss(predictions[:, 0], batch[1][:, 0])
        other_losses = binary_loss(predictions[:, 1:], batch[1][:, 1:])
        total_loss = watch_time_loss + other_losses
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        average_loss += total_loss.item() 
        watch_time_loss1 += watch_time_loss.item()
        other_losses1 += other_losses.item()

    print(f"Average loss: {average_loss / len(dataloader)}")
    print(f"Average watch time loss: {watch_time_loss1 / len(dataloader)}")
    print(f"Average other losses: {other_losses1 / len(dataloader)}")
    

    model.eval() # switches the model to evaluation mode, disabling training-specific behavior like dropout
    with torch.no_grad(): # dont save the gradients during validation because we are not training the model during validation
        average_val_loss = 0
        watch_time_loss1 = 0
        other_losses1 = 0
        for batch in DataLoader(eval_data, batch_size=32, shuffle=False):
            user_vector = user_embedding(batch[0][:, 0])
            post_vector = post_embedding(batch[0][:, 1])
            combined = torch.cat((user_vector , post_vector), dim=1)
            predictions = model(combined)
            watch_time_loss = loss(predictions[:, 0], batch[1][:, 0])
            other_losses = binary_loss(predictions[:, 1:], batch[1][:, 1:])
            total_loss = watch_time_loss + other_losses
            average_val_loss += total_loss.item()
            watch_time_loss1 += watch_time_loss.item()
            other_losses1 += other_losses.item()

        watch_time_loss1 /= len(DataLoader(eval_data, batch_size=32, shuffle=False))
        other_losses1 /= len(DataLoader(eval_data, batch_size=32, shuffle=False))
        average_val_loss /= len(DataLoader(eval_data, batch_size=32, shuffle=False))

    model.train() # turn the model back into training mode so that it can update the weights during training in next loop

    print(f"Average validation loss: {average_val_loss}")
    print(f"Average validation watch time loss: {watch_time_loss1}")
    print(f"Average validation other losses: {other_losses1}")


total_baseline_loss = 0
for batch in DataLoader(eval_data, batch_size=32, shuffle=False):
    valuesforeval = batch[1][:, 0]
    baseline_predictions = torch.full_like(valuesforeval, average_watch_time)
    loss_baseline = loss(baseline_predictions, valuesforeval)
    total_baseline_loss += loss_baseline.item()

print(f"Baseline loss: {total_baseline_loss / len(DataLoader(eval_data, batch_size=32, shuffle=False))}")

torch.save(model.state_dict(), "models/weights/model.pth")
torch.save(user_embedding.state_dict(), "models/weights/user_embedding.pth")
torch.save(post_embedding.state_dict(), "models/weights/post_embedding.pth")
