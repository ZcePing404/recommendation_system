import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from general_functions import count_co_rated_items, shrinkage


def get_similar_users_adjusted(selected_user_id, train_matrix, top_n_users=20):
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