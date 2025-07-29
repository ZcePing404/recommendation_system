import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from general_functions import count_co_rated_items, get_min_number_of_ratings, qualify_users, shrinkage


def get_similar_movies_adjusted(user_id, ratings_df, top_n_users=10, top_n_movies=10, min_co_ratings=75, shrinkage_beta=100):
    # Create user-movie matrix
    movie_user_matrix = ratings_df.pivot_table(index='movieId', columns='userId', values='rating')

    # Count co-rated items with the target user
    co_rating_counts = count_co_rated_items(movie_user_matrix, user_id)
    #print("CO-RATING COUNTS:", co_rating_counts)

    # Determine minimum co-rating threshold
    threshold = get_min_number_of_ratings(co_rating_counts, min_co_ratings)
    #print("THRESHOLD:", threshold)

    # Identify qualified users
    qualified_users = qualify_users(co_rating_counts, threshold)
    if user_id not in qualified_users:
        qualified_users.append(user_id)

    # Create user-movie matrix for qualified users
    user_pivot_table = ratings_df[ratings_df['userId'].isin(qualified_users)].pivot_table(index='userId', columns='movieId', values='rating')

    # Compute user mean ratings
    user_means = user_pivot_table.mean(axis=1)

    # Then subtract user's mean rating remove biasness (adjusting)
    ratings_adjusted = user_pivot_table.sub(user_means, axis=0)
    ratings_filled = ratings_adjusted.fillna(0)

    # Compute cosine similarity between users (adjusted cosine)
    similarity_matrix = cosine_similarity(ratings_filled)
    similarity_df = pd.DataFrame(similarity_matrix, index=ratings_filled.index, columns=ratings_filled.index)

    # similar users (remove the user itself)
    similar_users = similarity_df[user_id].drop(user_id).sort_values(ascending=False)

    # Shrinkage adjustment
    shrunk_similar_users = shrinkage(similar_users, co_rating_counts, beta=shrinkage_beta)
    shrunk_similar_users = shrunk_similar_users.sort_values(ascending=False)    

    # Select top N similar users
    top_similar_users = shrunk_similar_users.head(top_n_users)
    sim_scores = top_similar_users.values       #used for weighting
    top_similar_user_ids = top_similar_users.index.tolist()     #collect their ids

    # Get movies the user has already rated
    user_rated_movies = set(user_pivot_table.loc[user_id].dropna().index)

    # Filter ratings from similar users, excluding movies already rated by selected user
    similar_users_ratings = user_pivot_table.loc[top_similar_user_ids]  
    similar_users_ratings = similar_users_ratings.drop(columns=user_rated_movies, errors='ignore')
    similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all')

    # Fill NA with 0, transpose then multiply each movie rating by simscores to calculate weighted ratng
    movie_scores = similar_users_ratings.fillna(0).T.dot(sim_scores)

    # Return top movie ids
    top_recommendations = pd.Series(movie_scores, index=movie_scores.index).sort_values(ascending=False).head(top_n_movies)

    #adjusted_cosine_similarity.csv
    user_rated_movies_list = user_pivot_table.loc[user_id].dropna().index.tolist()
    selected_user_ratings = user_pivot_table.loc[[user_id], user_rated_movies_list]
    similar_users_ratings_filtered = user_pivot_table.loc[top_similar_user_ids, user_rated_movies_list]
    combined_ratings = pd.concat([selected_user_ratings, similar_users_ratings_filtered])
    combined_ratings.to_csv("output/adjusted_cosine_similarity.csv")

    return top_recommendations.index.tolist()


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