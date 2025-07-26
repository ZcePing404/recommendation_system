import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

def get_similar_movies_pearson(selected_user_id, ratings_df, top_n_users=10, top_n_movies=10):
    ratings_matrix = ratings_df.pivot_table(index='movieId', columns='userId', values='rating')
    target_user = ratings_matrix[selected_user_id]
    # print("target user:", target_user)
    similar_users = ratings_matrix.corrwith(target_user)
    similar_users = similar_users.sort_values(ascending=False)
    # print("similar user:", similar_users)
    similar_users = similar_users.drop(labels=[selected_user_id])      #remove target user from the Series

    user_similarity_scores = list(similar_users.head(top_n_users))    #to calculate weighted ratings
    top_similar_users_id = list(similar_users.head(top_n_users).index)
    print(top_similar_users_id)
    # Get the movies that are rated by the similar users
    # movies_rated_by_other_users = ratings_df.loc[ratings_df['userId'].isin(top_similar_users_id)]
    # movies_rated_by_target_user = ratings_df.loc[ratings_df['userId'] == selected_user_id]

    # movies_rated_by_target_user = set(movies_rated_by_target_user['movieId'])
    # movies_not_rated_by_target_user = movies_rated_by_other_users.loc[~movies_rated_by_other_users['movieId'].isin(movies_rated_by_target_user)]
    # movies_not_rated_by_target_user = set(movies_not_rated_by_target_user['movieId'])

    ratings_matrix = ratings_matrix.T
    user_rated_movies = ratings_matrix[selected_user_id].dropna().index.tolist()
    sorted_movie_ids = sorted(user_rated_movies) 
    print(sorted_movie_ids)
    # Remove the user rated movies
    # similar_users_ratings = user_pivot_table.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')
    selected_user_ratings = ratings_matrix.loc[sorted_movie_ids, [selected_user_id]].T
    similar_users_ratings = ratings_matrix.loc[sorted_movie_ids, top_similar_users_id].T
    combined_ratings = pd.concat([selected_user_ratings, similar_users_ratings]) #combine two pivot table
    combined_ratings.to_csv("output/person_similarity.csv")

    # Calculate the weighted ratings of the movies
    similar_user_movie_matrix = ratings_matrix.T.loc[top_similar_users_id]
    # print(similar_user_movie_matrix)
    movie_weighted_ratings = similar_user_movie_matrix.fillna(0).T.dot(user_similarity_scores)
    # print(movie_weighted_ratings)
    top_movie_scores = pd.Series(movie_weighted_ratings, index=movie_weighted_ratings.index).sort_values(ascending=False).head(top_n_movies)
    return top_movie_scores.index.tolist()