import numpy as np
from users.py import topics

class Post:
    def __init__(self, unique_id , topic , secondary_topics , quality_score , duration , creator_id , published_time):
        self.unique_id = unique_id
        self.topic = topic
        self.secondary_topics = secondary_topics
        self.quality_score = quality_score
        self.duration = duration
        self.creator_id = creator_id
        self.published_time = published_time

def generate_topic():
    return np.random.choice(topics)