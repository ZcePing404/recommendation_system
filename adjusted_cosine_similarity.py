import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def get_similar_movies_adjusted(user_id, ratings_df, top_n_users=10, top_n_movies=10):
    # Create user-movie matrix
    user_pivot_table = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')

    # Compute user mean ratings
    user_means = user_pivot_table.mean(axis=1)

    # Then subtract user's mean rating remove biasness (adjusting)
    ratings_adjusted = user_pivot_table.sub(user_means, axis=0)
    ratings_filled = ratings_adjusted.fillna(0)

    # Compute cosine similarity between users (adjusted cosine)
    similarity_matrix = cosine_similarity(ratings_filled)
    similarity_df = pd.DataFrame(similarity_matrix, index=ratings_filled.index, columns=ratings_filled.index)

    # Get top N similar users (remove the user itself)
    similar_users = similarity_df[user_id].drop(index=user_id).sort_values(ascending=False)
    top_similar_users = similar_users.head(top_n_users)
    sim_scores = top_similar_users.values       #used for weighting
    top_similar_user_ids = top_similar_users.index.tolist()     #collect their ids

    # Get movies the user has already rated
    user_rated_movies = set(user_pivot_table.loc[user_id].dropna().index)

    # Filter ratings from similar users, excluding movies already rated by selected user
    similar_users_ratings = user_pivot_table.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')
    similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all')

    # Fill NA with 0, transpose then multiply each movie rating by simscores to calculate weighted ratng
    weighted_ratings = similar_users_ratings.fillna(0).T.dot(sim_scores)
    movie_scores = pd.Series(weighted_ratings, index=weighted_ratings.index)

    # Return top movie ids
    top_recommendations = movie_scores.sort_values(ascending=False).head(top_n_movies)
    #print('Adjusted', top_recommendations)
    return top_recommendations.index.tolist()
