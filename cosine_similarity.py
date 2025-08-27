import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from general_functions import count_co_rated_items, shrinkage

def get_similar_user_cosine(selected_user_id, train_matrix, top_n_users=20):
    # remove the row that all is NaN value
    user_movie_matrix = train_matrix.dropna(how="all")
     
    # Fill missing values with movie average (helps compute similarity)
    user_movie_matrix = user_movie_matrix.apply(lambda row: row.fillna(row.mean()), axis=1)

    # Compute cosine similarity between users
    similarity_matrix = cosine_similarity(user_movie_matrix)
    similarity_df = pd.DataFrame(similarity_matrix, index=user_movie_matrix.index, columns=user_movie_matrix.index)

    # Get top N similar users (excluding self)
    similar_users = similarity_df[selected_user_id].drop(index=selected_user_id).sort_values(ascending=False)

    # Get the co-rated item and use at least 75% total number of co-rated movie as beta
    user_rating_count_dict = count_co_rated_items(train_matrix.T, selected_user_id)
    shrunk_similar_users = shrinkage(similar_users, user_rating_count_dict).sort_values(ascending=False)

    top_similar_users = shrunk_similar_users.head(top_n_users).index.tolist()
    similarity_scores = shrunk_similar_users.head(top_n_users).to_dict()

    # Build the filtered rating matrix
    all_user_ids = [selected_user_id] + top_similar_users
    filtered_ratings_matrix = train_matrix.loc[all_user_ids]

    return filtered_ratings_matrix, similarity_scores
    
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

