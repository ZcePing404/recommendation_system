import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

def get_similar_movies_pearson(selected_user_id, ratings_df, top_n=10):
    ratings_matrix = ratings_df.pivot_table(index='movieId', columns='userId', values='rating')
    target_user = ratings_matrix[selected_user_id]
    similar_users = ratings_matrix.corrwith(target_user)
    similar_users = similar_users.sort_values(ascending=False)
    similar_users = similar_users.drop(labels=[selected_user_id])      #remove target user from the Series
    user_similarity_scores = list(similar_users.head(20))    #to calculate weighted ratings
    top_similar_users_id = list(similar_users.head(20).index)
    # Get the movies that are rated by the similar users
    movies_rated_by_other_users = ratings_df.loc[ratings_df['userId'].isin(top_similar_users_id)]
    movies_rated_by_target_user = ratings_df.loc[ratings_df['userId'] == selected_user_id]
    movies_rated_by_target_user = set(movies_rated_by_target_user['movieId'])
    movies_not_rated_by_target_user = movies_rated_by_other_users.loc[~movies_rated_by_other_users['movieId'].isin(movies_rated_by_target_user)]
    movies_not_rated_by_target_user = set(movies_not_rated_by_target_user['movieId'])
    # Calculate the weighted ratings of the movies
    similar_user_movie_matrix = ratings_matrix.T.loc[top_similar_users_id]
    movie_weighted_ratings = similar_user_movie_matrix.fillna(0).T.dot(user_similarity_scores)
    top_movie_scores = pd.Series(movie_weighted_ratings, index=movie_weighted_ratings.index).sort_values(ascending=False).head(top_n)
    return top_movie_scores.index.tolist()