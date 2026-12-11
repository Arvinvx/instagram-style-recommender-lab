from simulation.storage import load_posts

posts = load_posts()


def rerank_posts(ranked_posts):
    feed = []
    remaining = ranked_posts.copy()

    while remaining:
        candidate = remaining[0]
        count = len(feed)

        if count >= 2:
            if posts[feed[-1]].topic == posts[candidate].topic and posts[feed[-2]].topic == posts[candidate].topic:
                for i in remaining:
                    if posts[i].topic != posts[candidate].topic:
                        feed.append(i)
                        remaining.remove(i)
                        break
                else:
                    feed.append(candidate)
                    remaining.remove(candidate)
            else:
                feed.append(candidate)
                remaining.remove(candidate)
        else:
            feed.append(candidate)
            remaining.remove(candidate)

    return feed