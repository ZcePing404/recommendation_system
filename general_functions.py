import numpy as np

#to calculate the number of similar movies rated by all users to the target users
#return dictionary {user1: overlap_count, user2: overlap_count...}
def count_co_rated_items(matrix, target_user):
    other_users = list(matrix.columns)
    target_user_movie_matrix = matrix.T.loc[target_user]
    target_user_movie_matrix = list(target_user_movie_matrix.dropna().index)
    count_of_similar_ratings = {}

    for user in other_users:
        count = 0
        for movies in target_user_movie_matrix:
            if not np.isnan(matrix.at[movies, user]):
                count += 1

        count_of_similar_ratings[user] = count

    return count_of_similar_ratings

#filters users who meet the minimum number of ratings (to prevent overfitting)
# return list [user1, user3, user10...]
def qualify_users(dictionary, minimum_rating_count):
    qualified_users = []
    for user, count in dictionary.items():
        if count >= minimum_rating_count:
            qualified_users.append(user)
    return qualified_users

# returns number, minimum number of overlaps
def get_min_number_of_ratings(ratings_count_dict, percentile):
    list_of_ratings_count = list(ratings_count_dict.values())
    return np.percentile(list_of_ratings_count, percentile)