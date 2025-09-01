import warnings
from general_functions import count_co_rated_items, shrinkage
warnings.filterwarnings("ignore", category=RuntimeWarning)


#Pearson correlation algorithm
def get_similar_users_pearson(selected_user_id, train_matrix, top_n_users=20):
    train_matrix = train_matrix.dropna(how="all").T

    user_rating_count_dict = count_co_rated_items(train_matrix, selected_user_id)
    target_user = train_matrix[selected_user_id]

    similar_users = train_matrix.corrwith(target_user)
    similar_users = shrinkage(similar_users, user_rating_count_dict)
    similar_users = similar_users.sort_values(ascending=False)
    similar_users = similar_users.drop(labels=[selected_user_id])  # remove target user from the Series

    top_similar_users_id = similar_users.head(top_n_users).index.to_list()
    user_similarity_scores = similar_users.head(top_n_users).to_dict()  # to calculate weighted ratings

    all_user_ids = [selected_user_id] + top_similar_users_id
    filtered_ratings_matrix = train_matrix.T.loc[all_user_ids]

    return filtered_ratings_matrix, user_similarity_scores

