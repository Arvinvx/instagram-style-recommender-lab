import json
from pathlib import Path


from simulation.users import User
from simulation.posts import Post

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

file_path_users = DATA_DIR / "users.json"
file_path_posts = DATA_DIR / "posts.json"


def save_users():
    with open(file_path_users, "w") as file:
        json.dump(data, file, indent=4)

def save_posts():
    with open(file_path_posts, "w") as file:
        json.dump(data, file, indent=4)

def load_users():
    pass

def load_posts():
    pass