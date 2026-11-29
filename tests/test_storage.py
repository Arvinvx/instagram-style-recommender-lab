# This test checks whether the save/load system actually works.

from simulation.users import users
from simulation.posts import posts
from simulation.storage import save_users, save_posts, load_users, load_posts

save_users(users)
save_posts(posts)

loaded_users = load_users()
loaded_posts = load_posts()

assert len(loaded_users) == len(users)
assert len(loaded_posts) == len(posts)

for original, loaded in zip(users, loaded_users):
    assert vars(original) == vars(loaded)

for original, loaded in zip(posts, loaded_posts):
    assert vars(original) == vars(loaded)

print("All storage tests passed!")