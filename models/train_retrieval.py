import pandas as pd
from training.dataset import InteractionDataset, df
from torch.utils.data import DataLoader

dataset = InteractionDataset(df)
DataLoader(dataset, batch_size=256, shuffle=True) # shuffle randomizes the order of the data points in each epoch, which can help improve model generalization and prevent overfitting.