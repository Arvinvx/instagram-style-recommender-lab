import numpy as np

topics = ['sports', 'music', 'technology', 'travel', 'food', 'fashion', 'movies', 'books', 'rich_lifestyle', 'gaming', 'art', 'photography', 'fitness', 'politics', 'science', 'history', 'nature', 'education', 'self_improvement', 'finance']


class User:
    def __init__(self , unique_id , interests, curiosity , patience , history):
        self.unique_id = unique_id
        self.interests = interests        
        self.curiosity = curiosity
        self.patience = patience
        self.history = []


def generate_interests():

    interests = {}


    shuffled_topics = np.random.permutation(topics)
    strong_interests = shuffled_topics[:3]
    moderate_interests = shuffled_topics[3:8]
    weak_interests = shuffled_topics[8:]

    for topic in strong_interests:
        interests[topic] = np.random.uniform(0.8, 1.0)
    for topic in moderate_interests:
        interests[topic] = np.random.uniform(0.4, 0.7)
    for topic in weak_interests:
        interests[topic] = np.random.uniform(0.0, 0.3)  

    return interests


users = []

for i in range(1000):
    curiosity = np.random.uniform(0.0, 1.0)
    patience = np.random.uniform(0.0, 1.0)

    user = User(i, generate_interests(), curiosity, patience)
    users.append(user)
