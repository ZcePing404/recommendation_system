import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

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

def split_target_user_ratings(matrix, target_user_id, test_size=0.2, random_state=42):
    # Step 1: Get all movies rated by the target user
    rated_movies = matrix.loc[target_user_id].dropna().index.tolist()
    
    # Step 2: Split into train and test
    _, test_movies = train_test_split(
        rated_movies, test_size=test_size, random_state=random_state
    )
    
    # Step 3: Create training matrix by masking test movie ratings
    training_matrix = matrix.copy()
    training_matrix.loc[target_user_id, test_movies] = float('nan')
    
    # Step 4: Store the true ratings of test movies
    actual_rating = matrix.loc[target_user_id, test_movies]
    
    return training_matrix, actual_rating

def predict_ratings(training_matrix, target_user_id, test_movies, similarity_scores):
    print(training_matrix) # can refer to user 414, it has a lot of rated movies which are not ever seen by the all other users
    predictions = {}

    for movie in test_movies:
        weighted_sum = 0
        similarity_sum = 0

        for neighbor_id in training_matrix.index:
            if neighbor_id == target_user_id:
                continue

            rating = training_matrix.loc[neighbor_id, movie]
            if not np.isnan(rating):
                similarity = similarity_scores.get(neighbor_id, 0)
                weighted_sum += similarity * rating
                similarity_sum += abs(similarity)

        if similarity_sum > 0 and not np.isnan(similarity_sum):
            predicted_rating = weighted_sum / similarity_sum
        else:
            predicted_rating = 3.0 # use mean rating as predict rating when all the other user didn't see this movie

        predictions[movie] = predicted_rating

    return predictions

def calculate_rmse(predicted_ratings, test_ratings):
    squared_errors = []

    for movie_id, actual_rating in test_ratings.items():
        predicted = predicted_ratings.get(movie_id, None)

        if predicted is not None and not np.isnan(predicted):
            error = predicted - actual_rating
            squared_errors.append(error ** 2)

    mse = np.mean(squared_errors)
    rmse = np.sqrt(mse)
    return rmse

