import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from general_functions import count_co_rated_items, shrinkage


def get_similar_movies_adjusted(selected_user_id, train_matrix, top_n_users=10):
    # remove the row that all is NaN value
    user_movie_matrix = train_matrix.dropna(how="all")
    # Compute user mean ratings
    user_means = user_movie_matrix.mean(axis=1)

    # Then subtract user's mean rating remove biasness (adjusting)
    ratings_adjusted = user_movie_matrix.sub(user_means, axis=0)
    ratings_filled = ratings_adjusted.fillna(0)

    # Compute cosine similarity between users (adjusted cosine)
    similarity_matrix = cosine_similarity(ratings_filled)
    similarity_df = pd.DataFrame(similarity_matrix, index=ratings_filled.index, columns=ratings_filled.index)

    # similar users (remove the user itself)
    similar_users = similarity_df[selected_user_id].drop(selected_user_id).sort_values(ascending=False)

    # Shrinkage adjustment
    user_rating_count_dict = count_co_rated_items(train_matrix.T, selected_user_id)
    shrunk_similar_users = shrinkage(similar_users, user_rating_count_dict).sort_values(ascending=False)  

    top_similar_users = shrunk_similar_users.head(top_n_users).index.tolist()
    similarity_scores = shrunk_similar_users.head(top_n_users).to_dict()

    # Build the filtered rating matrix
    all_user_ids = [selected_user_id] + top_similar_users
    filtered_ratings_matrix = train_matrix.loc[all_user_ids]

    return filtered_ratings_matrix, similarity_scores

# Generate adjsuted_cosine_similarity.csv
    # Combine selected user and top similar users
    # all_user_ids = [user_id] + top_similar_user_ids

    # # Get their ratings
    # combined_ratings = user_pivot_table.loc[all_user_ids]

    # # Keep only the columns (movies) that the selected user has rated
    # rated_movies = user_pivot_table.loc[user_id].dropna().index
    # filtered_ratings = combined_ratings[rated_movies]

    # # Save to CSV
    # filtered_ratings.to_csv("output/adjsuted_cosine_similarity.csv")
    
# Generate similarity_user_rating1.csv 
    # all_user_ids = [user_id] + top_similar_user_ids

    # combined_ratings = user_pivot_table.loc[all_user_ids]
    
    # combined_ratings = combined_ratings.dropna(axis=1, how='all')
    # combined_ratings.to_csv("output/similar_user_rating2.csv")