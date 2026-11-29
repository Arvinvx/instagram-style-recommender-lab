from simulation.users import users
from simulation.posts import posts
from simulation.behavior import calculate_relevance, calculate_watch_time, simulate_interaction

user = users[0]
post = posts[0]

while assert 0 <= relevance <= 1
interaction = simulate_interaction(user, post)
print(interaction)