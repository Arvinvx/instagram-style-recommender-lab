import numpy as np

topics = ['sports', 'music', 'technology', 'travel', 'food', 'fashion', 'movies', 'books', 'rich_lifestyle', 'gaming']

strong_interests = np.random.choice(topics, size=3, replace=False)
moderate_interests = np.random.choice(topics, size=3, replace=False)
weak_interests = np.random.choice(topics, size=3, replace=False)

class User:
    def __init__(self , unique_id , interests):
        self.unique_id = unique_id
        self.interests = interests        