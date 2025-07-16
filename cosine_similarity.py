import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def get_similar_movies(selected_movie_id, ratings_df, top_n=10):
    # Create movie-user matrix (rows: movies, columns: users)
    pivot_filled = ratings_df.pivot_table(index='movieId', columns='userId', values='rating')
    movie_user_matrix = pivot_filled.apply(lambda x: x.fillna(x.mean()), axis=1) #handle NaN value using impute method that calculate each movie self mean rate

    # Compute cosine similarity between movies (rows)
    cosine_sim = cosine_similarity(movie_user_matrix) #calculate the value between each of the movie

    # Wrap into DataFrame for easier access
    similarity_df = pd.DataFrame(cosine_sim, index=movie_user_matrix.index, columns=movie_user_matrix.index)

    # Get top N similar movies
    if selected_movie_id not in similarity_df.index:
        return pd.DataFrame()  # return empty if movie not found

    sim_scores = similarity_df[selected_movie_id].sort_values(ascending=False)

    top_movie_ids = sim_scores.iloc[1:top_n+1].index  # exclude self (first row)

    # Return result as DataFrame of similar movies
    return top_movie_ids