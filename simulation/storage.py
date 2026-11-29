import json
from pathlib import Path


from simulation import posts
from simulation.users import User
from simulation.posts import Post

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

file_path_users = DATA_DIR / "users.json"
file_path_posts = DATA_DIR / "posts.json"


def save_users(users):
    data = []
    for user in users:
        data.append(vars(user))
    with open(file_path_users, "w") as file:
        json.dump(data, file, indent=4)

def save_posts(posts):
    data = []
    for post in posts:
        data.append(vars(post))
    with open(file_path_posts, "w") as file:
        json.dump(data, file, indent=4)

def load_users():
    with open(file_path_users, "r") as file:
        data = json.load(file) # converts JSON into Python dictionaries.
        users = []
        for user_data in data:
            history = user_data.pop("history", [])
            user = User(**user_data) # convert dictionary to User object
            user.history = history
            users.append(user)
    return users

def load_posts():
    with open(file_path_posts, "r") as file:
        data = json.load(file)
        posts = []
        for post_data in data:
            post = Post(**post_data)
            posts.append(post)
    return posts

# this folder is because we want to store the data in a separate folder called "data" which is located in the parent directory of the current file. The data folder will contain two JSON files: "users.json" and "posts.json". These files will be used to store the user and post data respectively.