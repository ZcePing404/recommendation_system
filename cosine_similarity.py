import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from general_functions import count_co_rated_items, get_min_number_of_ratings, qualify_users, shrinkage

def get_similar_user_cosine(selected_user_id, ratings_df, top_n_users=10, top_n_movies=10):
    # Create user-movie matrix
    user_pivot_table = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')

    # Fill missing values with movie average (helps compute similarity)
    user_movie_matrix = user_pivot_table.apply(lambda row: row.fillna(row.mean()), axis=1)

    # Compute cosine similarity between users
    similarity_matrix = cosine_similarity(user_movie_matrix)
    similarity_df = pd.DataFrame(similarity_matrix, index=user_movie_matrix.index, columns=user_movie_matrix.index)

    # Get top N similar users (excluding self)
    similar_users = similarity_df[selected_user_id].drop(index=selected_user_id).sort_values(ascending=False)

    # Get the co-rated item and use at least 75% total number of co-rated movie as beta
    user_rating_count_dict = count_co_rated_items(user_pivot_table.T, selected_user_id)
    minimum_rating_count = get_min_number_of_ratings(user_rating_count_dict, 75)
    shrunk_similar_users = shrinkage(similar_users, user_rating_count_dict, minimum_rating_count)
    shrunk_similar_users = shrunk_similar_users.sort_values(ascending=False)

    top_similar_users = shrunk_similar_users.head(top_n_users).index.tolist()
    similarity_scores = shrunk_similar_users.head(top_n_users).to_dict()

    # Build the filtered rating matrix
    all_user_ids = [selected_user_id] + top_similar_users
    combined_ratings = user_pivot_table.loc[all_user_ids]
    rated_movies = user_pivot_table.loc[selected_user_id].dropna().index
    filtered_ratings = combined_ratings[rated_movies]

    return filtered_ratings, similarity_scores

    # sim_scores = top_similar_users.values  # numpy array
    # top_similar_user_ids = top_similar_users.index.tolist()

    # # Get the list of user rated movies
    # user_rated_movies = set(user_pivot_table.loc[selected_user_id].dropna().index)

    # # Remove the user rated movies
    # similar_users_ratings = user_pivot_table.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')
    # similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all') # Remove the unrated movie column by the similar user

    # # Weighted sum of ratings and sum of similarities
    # weighted_ratings = similar_users_ratings.fillna(0).T.dot(sim_scores) #fillna(0) to prevent result is NaN value
    # # Convert to Series and clean
    # movie_scores = pd.Series(weighted_ratings, index=weighted_ratings.index)

    # # Return top N recommended movie IDs
    # top_recommendations = movie_scores.sort_values(ascending=False).head(top_n_movies)
    
# Generate cosine_similarity.csv
    # all_user_ids = [selected_user_id] + top_similar_user_ids

    # combined_ratings = user_pivot_table.loc[all_user_ids]

    # rated_movies = user_pivot_table.loc[selected_user_id].dropna().index
    # filtered_ratings = combined_ratings[rated_movies]
    # filtered_ratings.to_csv("output/cosine_similarity.csv")
    
# Generate similarity_user_rating1.csv 
    # all_user_ids = [selected_user_id] + top_similar_user_ids

    # combined_ratings = user_pivot_table.loc[all_user_ids]
    
    # combined_ratings = combined_ratings.dropna(axis=1, how='all')
    # combined_ratings.to_csv("output/similar_user_rating1.csv")

    # return top_recommendations.index.tolist()  # return as list of movie IDs

