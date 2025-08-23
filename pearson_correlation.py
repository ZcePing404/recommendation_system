import pandas as pd
import numpy as np
import warnings
from general_functions import count_co_rated_items, get_min_number_of_ratings, qualify_users
warnings.filterwarnings("ignore", category=RuntimeWarning)


#Pearson correlation algorithm
def get_similar_movies_pearson(selected_user_id, ratings_df, top_n):

    ratings_matrix = ratings_df.pivot_table(index='movieId', columns='userId', values='rating')

    user_rating_count_dict = count_co_rated_items(ratings_matrix, selected_user_id)

    target_user = ratings_matrix[selected_user_id]

    similar_users = ratings_matrix.corrwith(target_user)
    similar_users = shrunk_pearson(similar_users, user_rating_count_dict)
    similar_users = similar_users.sort_values(ascending=False)
    similar_users = similar_users.drop(labels=[selected_user_id])  # remove target user from the Series

    user_similarity_scores = list(similar_users.head(20))  # to calculate weighted ratings
    top_similar_users_id = list(similar_users.head(20).index)

    # Get the movies that are rated by the similar users
    movies_rated_by_other_users = ratings_df.loc[ratings_df['userId'].isin(top_similar_users_id)]
    movies_rated_by_target_user = ratings_df.loc[ratings_df['userId'] == selected_user_id]
    movies_rated_by_target_user = list(set(movies_rated_by_target_user['movieId']))
    movies_not_rated_by_target_user = movies_rated_by_other_users.loc[
        ~movies_rated_by_other_users['movieId'].isin(movies_rated_by_target_user)]
    movies_not_rated_by_target_user = list(set(movies_not_rated_by_target_user['movieId']))

    # Calculate the weighted ratings of the movies
    similar_user_movie_matrix = ratings_matrix.T.loc[top_similar_users_id]  # only involve the similar users
    similar_user_movie_matrix = similar_user_movie_matrix.T.loc[
        movies_not_rated_by_target_user]  # only involve the movies rated by similar users but not by target users
    movie_weighted_ratings = similar_user_movie_matrix.fillna(0).dot(user_similarity_scores)
    top_movie_scores = pd.Series(movie_weighted_ratings, index=movie_weighted_ratings.index).sort_values(
        ascending=False).head(top_n)

    return top_movie_scores.index.tolist()


def shrunk_pearson(corr_series, co_rated_items_dict, beta_value=20):
    indexList = []
    valueList = []
    for ind, val in corr_series.items():
        indexList.append(ind)
        n_of_corr_items = co_rated_items_dict[ind]
        adjusted_score = val * (n_of_corr_items  / (n_of_corr_items + beta_value))
        valueList.append(adjusted_score)

    return pd.Series(valueList, index=indexList)

# Generate pearson_similarity.csv
    # user_rated_movies = ratings_matrix[selected_user_id].dropna().index.tolist()
    # sorted_movie_ids = sorted(user_rated_movies) 
    # # Remove the user rated movies
    # selected_user_ratings = ratings_matrix.loc[sorted_movie_ids, [selected_user_id]]

    # similar_users_ratings = ratings_matrix.loc[sorted_movie_ids, top_similar_users_id]
    # print(similar_users_ratings)
    # combined_ratings = pd.concat([selected_user_ratings.T, similar_users_ratings.T]) #combine two pivot table
    # print(combined_ratings)
    # combined_ratings.to_csv("output/pearson_similarity.csv")

# Generate similarity_user_rating3.csv
    # # 1. Get movies rated by the selected user
    # user_rated_movies = ratings_matrix[selected_user_id].dropna().index.tolist()
    # # 2. Get movies rated by similar users
    # similar_users_rated_movies = ratings_matrix[top_similar_users_id].dropna(how='all').index.tolist()
    # # 3. Combine and deduplicate
    # all_relevant_movies = sorted(set(user_rated_movies + similar_users_rated_movies))
    # # 4. Filter rows for all relevant movies
    # selected_user_ratings = ratings_matrix.loc[all_relevant_movies, [selected_user_id]]
    # similar_users_ratings = ratings_matrix.loc[all_relevant_movies, top_similar_users_id]

    # # 5. Combine into one table (users as rows, movies as columns)
    # combined_ratings = pd.concat([selected_user_ratings.T, similar_users_ratings.T])
    # combined_ratings.to_csv("output/similar_user_ratings3.csv")

