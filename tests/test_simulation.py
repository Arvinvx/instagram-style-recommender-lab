import numpy as np

from simulation.users import users
from simulation.posts import posts
from simulation.behavior import calculate_relevance, calculate_watch_time, simulate_interaction

user = users[0]
post = posts[0]

high_relevance = []
low_relevance = []

for i in range(1000):

    user = np.random.choice(users)
    post = np.random.choice(posts)

    relevance = calculate_relevance(user, post)
    interaction = simulate_interaction(user, post)
    watch_fraction = interaction["watch_time"] / post.duration

    assert 0 <= relevance <= 1
    assert 0 <= interaction["watch_time"] <= post.duration
    assert len(interaction) == 9

    if relevance > 0.7:
        high_relevance.append(watch_fraction)
    elif relevance < 0.3:
        low_relevance.append(watch_fraction)



print("All 1000 interaction tests passed!")
print("High relevance average:", np.mean(high_relevance))
print("Low relevance average:", np.mean(low_relevance))


