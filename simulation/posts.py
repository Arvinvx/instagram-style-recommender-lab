import numpy as np
from simulation.users import topics

related_topics = {
    "sports": ["fitness", "self_improvement", "travel"],
    "music": ["art", "movies", "fashion"],
    "technology": ["science", "gaming", "education"],
    "travel": ["nature", "photography", "food"],
    "food": ["travel", "fitness", "rich_lifestyle"],
    "fashion": ["art", "photography", "rich_lifestyle"],
    "movies": ["music", "art", "books"],
    "books": ["education", "history", "self_improvement"],
    "rich_lifestyle": ["finance", "fashion", "travel"],
    "gaming": ["technology", "sports", "movies"],
    "art": ["photography", "music", "fashion"],
    "photography": ["art", "travel", "nature"],
    "fitness": ["sports", "food", "self_improvement"],
    "politics": ["history", "finance", "education"],
    "science": ["technology", "nature", "education"],
    "history": ["politics", "books", "education"],
    "nature": ["science", "travel", "photography"],
    "education": ["science", "books", "technology"],
    "self_improvement": ["fitness", "education", "finance"],
    "finance": ["rich_lifestyle", "politics", "self_improvement"]
} # Ai wrote this not me obviously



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

def generate_secondary_topics(topic):
    available_topics = related_topics.get(topic)
    secondary_topics = {}

    if available_topics:
        selected_topics = np.random.choice(available_topics, size=2, replace=False)
        for sec_topic in selected_topics:
            secondary_topics[sec_topic] = np.random.uniform(0.1, 0.7)

        return secondary_topics

    else:
        return {}


posts = []

for i in range(20000):
    unique_id = i
    topic = generate_topic()
    secondary_topics = generate_secondary_topics(topic)
    quality_score = np.random.uniform(0.0, 1.0)
    duration = np.random.uniform(5, 60) # Duration in seconds
    creator_id = np.random.randint(1, 1001) # Assuming there are 1000 creators
    published_time = np.random.randint(-30, 1) 

    post = Post(unique_id, topic, secondary_topics, quality_score, duration, creator_id, published_time)
    posts.append(post)

