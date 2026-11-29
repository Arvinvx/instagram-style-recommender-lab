import math
import numpy as np

def calculate_relevance(user,post): # How closely the video's topics match the user's interests.

    interestinpost = user.interests[post.topic]  # Gets the user's interest in the main topic
    postweight = post.secondary_topics # Gets the dictionary containing secondary topics and their weights.

    for topic, weight in postweight.items(): # Extracts each topic and its weight from the dictionary.
        interestinpost += user.interests[topic] * weight # user.interests[topic] It simply retrieves how much the user likes the current secondary topic. and weight comes from the post's dictionary

    Denominator = 1 + sum(postweight.values()) 

    relevance = interestinpost / Denominator 
    return relevance


def calculate_watch_time(user, post, relevance):
    noise = np.random.normal(0, 0.05)


    R = relevance * 0.5
    Q = post.quality_score * 0.25
    P = user.patience * 0.15
    C = user.curiosity * 0.1 * (1 - relevance)   # It makes curiosity matter more when the user is less interested in the video, and less when they're already interested.

    F = R + Q + P + C + noise # percent of the video the user will watch like %50 of the video or %100 of the video or ....

    F = np.clip(F, 0, 1) # same as if else statement, if F < 0 then F = 0, if F > 1 then F = 1, else F = F

    
    watch_time = post.duration * F # actual watch time in seconds based on the percentage of the video the user will watch.
    return watch_time

def simulate_interaction(user, post):
    relevance = calculate_relevance(user, post)
    watch_time = calculate_watch_time(user, post, relevance)
    watch_fraction = watch_time / post.duration # the percentage of the video the user watched

    
    P_like = 0.5 * relevance + 0.2 * post.quality_score + 0.3 * watch_fraction
    P_share = 0.15 * (0.4 * relevance + 0.4 * post.quality_score + 0.2 * watch_fraction)
    P_replay = 0.1 * (0.3 * relevance + 0.2 * post.quality_score + 0.5 * watch_fraction)
    P_comment = 0.05 * (0.5 * relevance + 0.2 * post.quality_score + 0.3 * watch_fraction)
    P_save = 0.1 * (0.5 * relevance + 0.4 * post.quality_score + 0.1 * watch_fraction)
    P_see_less = 0.1 * (0.7 * (1 - relevance) + 0.3 * (1 - watch_fraction)) # Basically, the less the user likes and watches a video, the higher the probability.
    P_follow = 0.03 * (0.5 * relevance + 0.3 * post.quality_score + 0.2 * watch_fraction)



    like = np.random.random() < P_like
    skip = watch_fraction < 0.1
    share = np.random.random() < P_share
    replay = np.random.random() < P_replay
    comment = np.random.random() < P_comment
    save = np.random.random() < P_save
    see_less = np.random.random() < P_see_less
    follow = np.random.random() < P_follow

    return {
        "watch_time": watch_time,
        "like": like,
        "skip": skip,
        "share": share,
        "replay": replay,
        "comment": comment,
        "save": save,
        "see_less": see_less,
        "follow": follow
    }


# Post weight represents how strongly a topic is present in the video

# For C in calculate_watch_time, We make curiosity affect watch time more when relevance(how closely the video's topics match the user's interests) is low and less when relevance is high, without changing the user's actual curiosity value.
# the reason is maybe the user is curious about the video but dont like the topic of the video