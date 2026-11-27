import numpy as np

topics = ['sports', 'music', 'technology', 'travel', 'food', 'fashion', 'movies', 'books', 'rich_lifestyle', 'gaming']


class User:
    def __init__(self , unique_id , interests):
        self.unique_id = unique_id
        self.interests = interests        


def generate_interests(num_interests,topics):

    shuffled_topics = np.random.permutation(topics)
    return np.random.choice(topics, size=num_interests, replace=False)
