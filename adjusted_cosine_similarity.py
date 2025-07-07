import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def get_similar_movies_adjusted(movie_id, ratings_df, top_n=10):
    movies = pd.read_csv('dataset/movies.csv')
    ratings_matrix = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')
    user_mean = ratings_matrix.mean(axis=1)
    ratings_adjusted = ratings_matrix.sub(user_mean, axis=0)
    ratings_filled = ratings_adjusted.fillna(0)
    item_similarity = cosine_similarity(ratings_filled.T)
    item_similarity_df = pd.DataFrame(item_similarity, index=ratings_filled.columns, columns=ratings_filled.columns)
    if movie_id not in item_similarity_df:
        return []
    similar_scores = item_similarity_df[movie_id].sort_values(ascending=False)[1:top_n+1]
    return list(similar_scores.index)

print(get_similar_movies_adjusted(1, pd.read_csv('dataset/ratings.csv')))