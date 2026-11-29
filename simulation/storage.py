import json
from pathlib import Path

from cloup import file_path

from simulation.users import User
from simulation.posts import Post

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def save_users():
    with open(file_path, "w") as file:
        json.dump(data, file, indent=4)

def save_posts():
    with open(file_path, "w") as file:
        json.dump(data, file, indent=4)

def load_users():
    pass

def load_posts():
    pass