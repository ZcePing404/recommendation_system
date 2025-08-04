import numpy as np
import pandas as pd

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

# shrinkage adjustment for similarity scores    #beta havent decide
def shrinkage(similarity_series, co_rating_counts, beta):
    shrunk = {}
    for user, sim in similarity_series.items():
        n_common = co_rating_counts.get(user, 0)
        if n_common > 0:
            factor = n_common / (n_common + beta)
        else:
            factor = 0
        shrunk[user] = sim * factor
    return pd.Series(shrunk).reindex_like(similarity_series)

def get_timestamp_for_target_user(df, target_user, percentile):
    timestamps = df[df['userId'] == target_user]
    timestamps = list(timestamps['timestamp'])
    return np.percentile(timestamps, percentile)

def split_rating_train_test(df, timestamp):
    user_rating_train = {}
    user_rating_test = {}
    for rows in df.itertuples():
        if rows.timestamp > timestamp:
            if rows.userId not in user_rating_test:
                user_rating_test[rows.userId] = [rows.movieId]
            else:
                user_rating_test[rows.userId].append(rows.movieId)
        else:
            if rows.userId not in user_rating_train:
                user_rating_train[rows.userId] = [rows.movieId]
            else:
                user_rating_train[rows.userId].append(rows.movieId)

    return user_rating_train, user_rating_test

def calculate_hit_rate(recommendations, test_data, target_user):
    count = 0
    for r in recommendations:
        if r in test_data[target_user]:
            count += 1
    return count

#No use one just see data
import itertools
def analyze_all_user_pairwise_coratings(ratings_df):
    user_ids = ratings_df['userId'].unique()
    user_pairs = list(itertools.combinations(user_ids, 2))  # unique pairs only

    co_rated_counts = []
    for u1, u2 in user_pairs:
        u1_ratings = ratings_df[ratings_df['userId'] == u1].set_index('movieId')['rating']
        u2_ratings = ratings_df[ratings_df['userId'] == u2].set_index('movieId')['rating']
        common_movies = u1_ratings.index.intersection(u2_ratings.index)
        co_rated_counts.append(len(common_movies))

    co_rated_array = np.array(co_rated_counts)
    print("--- Unique Co-Rated Item Distribution (All Users) ---")
    print(f"Pairs analyzed: {len(user_pairs)}")
    print(f"Min co-rated: {co_rated_array.min()}")
    print(f"Max co-rated: {co_rated_array.max()}")
    print(f"Mean: {co_rated_array.mean():.2f}")
    print(f"Median: {np.median(co_rated_array)}")
    print(f"75th Percentile: {np.percentile(co_rated_array, 75)}")
    print(f"95th Percentile: {np.percentile(co_rated_array, 95)}")

    return co_rated_array

    #put into app.py to see results
    #from general_functions import analyze_all_user_pairwise_coratings
    #analyze_all_user_pairwise_coratings(rating_df)