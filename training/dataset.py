import pandas as pd
import torch
from torch.utils.data import Dataset

from simulation.storage import load_posts

df = pd.read_csv("data/interactions.csv")
posts = load_posts()

durations = {}
for post in posts:
    durations[post.unique_id] = post.duration

watch_fractions = df["watch_time"] / df["post_id"].map(durations)

df["engagement_score"] = ( # the score for how much the user liked the post, based on their interactions with it. 
    0.40 * watch_fractions
    + 0.30 * df["share"]
    + 0.25 * df["like"]
    + 0.15 * df["replay"]
    + 0.15 * df["follow"]
    + 0.10 * df["save"]
    + 0.05 * df["comment"]
    - 0.15 * df["skip"]
    - 0.40 * df["see_less"]
)


class InteractionDataset(Dataset):
    def __init__(self, data):
        self.df = data
        self.user_ids = torch.tensor(data["user_id"].to_numpy(), dtype=torch.long)
        self.post_ids = torch.tensor(data["post_id"].to_numpy(), dtype=torch.long)
        self.scores = torch.tensor(data["engagement_score"].to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.df) 
    
    def __getitem__(self, index):
        
        return {
            "user_id": self.user_ids[index],
            "post_id": self.post_ids[index],
            "engagement_score": self.scores[index],
        }


if __name__ == "__main__":
    dataset = InteractionDataset(df)

    print(len(dataset))
    print(dataset[0])



# __getitem__ ---> Why? During training, our neural network needs to receive interaction data to learn from. __getitem__() allows PyTorch to retrieve that data.