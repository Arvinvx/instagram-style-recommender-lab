import torch
import torch.nn as nn

from simulation.storage import load_users, load_posts

users = load_users()  
post = load_posts()  


### Model implementation ###

network = nn.Linear(64, 9)

embedding_dim = 32
user_embedding = nn.Embedding(len(users), embedding_dim) 
post_embedding = nn.Embedding(len(post), embedding_dim)

network.load_state_dict(torch.load("models/weights/model.pth"))
user_embedding.load_state_dict(torch.load("models/weights/user_embedding.pth"))
post_embedding.load_state_dict(torch.load("models/weights/post_embedding.pth"))
sigmoid = nn.Sigmoid()


network.eval() # evaluate mode


def rank_posts(user_id, post_ids):
    durations = []
    for ids in post_ids:
        duration = post[ids].duration
        durations.append(duration)

    tensor_durations = torch.tensor(durations, dtype=torch.float32)


    user_tensor = torch.tensor(user_id, dtype=torch.long)
    post_tensor = torch.tensor(post_ids, dtype=torch.long)
 
    user_embedded = user_embedding(user_tensor).unsqueeze(0)  # unsqueeze(0) adds a row dimension, changing (32,) to (1, 32).
    user_embedded = user_embedded.expand(len(post_ids), -1) # expand() repeats the user embedding for every post so that each post can be combined with the same user's information using torch.cat(). -1 also expands to three rows while keeping the columns unchanged
    post_embedded = post_embedding(post_tensor)

    combined_input = torch.cat((user_embedded, post_embedded), dim=1)
    predictions = network(combined_input)
    watch_time = predictions[:, 0]  # Extract the watch time predictions
    other_interactions = predictions[:, 1:]  # Extract the other interaction predictions
    watch_fraction = watch_time / tensor_durations
    sigmoid_other_interactions = sigmoid(other_interactions)  # Apply sigmoid to other interaction predictions

    score = (
        0.40 * watch_fraction
        + 0.25 * sigmoid_other_interactions[:, 0]
        + 0.30 * sigmoid_other_interactions[:, 1]
        + 0.15 * sigmoid_other_interactions[:, 2]
        + 0.15 * sigmoid_other_interactions[:, 3]
        + 0.10 * sigmoid_other_interactions[:, 4]
        + 0.05 * sigmoid_other_interactions[:, 5]
        - 0.15 * sigmoid_other_interactions[:, 6]
        - 0.40 * sigmoid_other_interactions[:, 7]
    )

    return score


