import numpy as np
import pandas as pd

from simulation.storage import load_users, load_posts
from simulation.behavior import simulate_interaction

users = load_users()

for i in load_users