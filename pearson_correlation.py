import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

def get_similar_movies_pearson(selected_user_id, ratings_df, top_n_users=10, top_n_movies=10):
    ratings_matrix = ratings_df.pivot_table(index='movieId', columns='userId', values='rating')
    target_user = ratings_matrix[selected_user_id]
    similar_users = ratings_matrix.corrwith(target_user)
    similar_users = similar_users.sort_values(ascending=False)
    similar_users = similar_users.drop(labels=[selected_user_id])      #remove target user from the Series

    user_similarity_scores = list(similar_users.head(top_n_users))    #to calculate weighted ratings
    top_similar_users_id = list(similar_users.head(top_n_users).index)

    # Get the movies that are rated by the similar users
    movies_rated_by_other_users = ratings_df.loc[ratings_df['userId'].isin(top_similar_users_id)]
    movies_rated_by_target_user = ratings_df.loc[ratings_df['userId'] == selected_user_id]
    movies_rated_by_target_user = set(movies_rated_by_target_user['movieId'])
    movies_not_rated_by_target_user = movies_rated_by_other_users.loc[~movies_rated_by_other_users['movieId'].isin(movies_rated_by_target_user)]
    movies_not_rated_by_target_user = set(movies_not_rated_by_target_user['movieId'])

    # Calculate the weighted ratings of the movies
    similar_user_movie_matrix = ratings_matrix.T.loc[top_similar_users_id]
    # print(similar_user_movie_matrix)
    movie_weighted_ratings = similar_user_movie_matrix.fillna(0).T.dot(user_similarity_scores)
    # print(movie_weighted_ratings)
    top_movie_scores = pd.Series(movie_weighted_ratings, index=movie_weighted_ratings.index).sort_values(ascending=False).head(top_n_movies)
    print("movie:", top_movie_scores.index.tolist())
    return top_movie_scores.index.tolist()

# Generate pearson_similarity.csv
    # user_rated_movies = ratings_matrix[selected_user_id].dropna().index.tolist()
    # sorted_movie_ids = sorted(user_rated_movies) 
    # # Remove the user rated movies
    # selected_user_ratings = ratings_matrix.loc[sorted_movie_ids, [selected_user_id]]

    # similar_users_ratings = ratings_matrix.loc[sorted_movie_ids, top_similar_users_id]
    # print(similar_users_ratings)
    # combined_ratings = pd.concat([selected_user_ratings.T, similar_users_ratings.T]) #combine two pivot table
    # print(combined_ratings)
    # combined_ratings.to_csv("output/similar_user_ratings3.csv")

# Generate similarity_user_rating3.csv
    # 1. Get movies rated by the selected user
    user_rated_movies = ratings_matrix[selected_user_id].dropna().index.tolist()
    # 2. Get movies rated by similar users
    similar_users_rated_movies = ratings_matrix[top_similar_users_id].dropna(how='all').index.tolist()
    # 3. Combine and deduplicate
    all_relevant_movies = sorted(set(user_rated_movies + similar_users_rated_movies))
    # 4. Filter rows for all relevant movies
    selected_user_ratings = ratings_matrix.loc[all_relevant_movies, [selected_user_id]]
    similar_users_ratings = ratings_matrix.loc[all_relevant_movies, top_similar_users_id]

    # 5. Combine into one table (users as rows, movies as columns)
    combined_ratings = pd.concat([selected_user_ratings.T, similar_users_ratings.T])
    combined_ratings.to_csv("output/similar_user_ratings3.csv")

