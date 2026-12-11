import torch
import numpy as np

from simulation.storage import load_users, load_posts
from recommendation.retrieval import indices
from recommendation.ranking import rank_posts
from recommendation.re_ranking import rerank_posts
from simulation.behavior import simulate_interaction


users = load_users()
posts = load_posts()

def generate_feed(user_id):
    user = user_id
    Top_500 = indices[user]  # indices is a NumPy array containing the IDs of the posts retrieved by FAISS for each user. (returns the top 500 post ids)
    with torch.no_grad():

        ranked_posts = rank_posts(user, Top_500)  # return engagement score for each post in the Top_500 list.
        postid_and_scores = []

        for post_id , score in zip(Top_500, ranked_posts):
            postid_and_scores.append((post_id, score))   
            
        sorted_list = sorted(postid_and_scores, key=lambda x: x[1], reverse=True)  # reserve = True to sort from biggest to smallest score. 
        sorted_post_ids = [x[0] for x in sorted_list]  # Extract the post IDs from the sorted list of tuples.
        reranked_posts = rerank_posts(sorted_post_ids)
        return reranked_posts   


feed = generate_feed(11)

for post_id in feed[:20]:
    print(post_id, posts[post_id].topic) # prints the post ID and the topic of the post for the first 20 posts in the feed.