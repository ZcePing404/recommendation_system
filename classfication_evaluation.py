from cosine_similarity import get_similar_user_cosine
from adjusted_cosine_similarity import get_similar_users_adjusted
from pearson_correlation import get_similar_users_pearson
from get_most_popular_movie import imdb_weighted_rating
from general_functions import get_timestamp_for_target_user, split_rating_train_test, weighted_recommendation
import pandas as pd


def find_relevant(recommendations, relevant_set, target_user):
    relevant_count = 0
    relevant_movies = relevant_set['movieId'].tolist()
    for r in recommendations:
        if r in relevant_movies:
            relevant_count += 1
    return relevant_count

def calculate_precision(relevant_movies, movies_recommended):
    return relevant_movies / movies_recommended

def calculate_recall(relevant_movies, movies_liked):
    return relevant_movies / movies_liked

def calculate_F1_score(precision, recall):
    return 2 * (precision * recall) / (precision + recall)

def get_movies(user, train_matrix, algorithm, top_n=20):

    final_user_matrix, final_similarity_scores = algorithm(user, train_matrix, top_n_users=20)
    user_rated_movies = set(final_user_matrix.loc[user].dropna().index)
    top_similar_user_ids = list(final_similarity_scores.keys())
    similar_users_ratings = final_user_matrix.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')
    similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all')
    recommendations = weighted_recommendation(similar_users_ratings, final_similarity_scores, 20)

    return recommendations


def get_most_popular_movies(ratings_df, user, top_n=20):
    C = ratings_df['rating'].mean()
    movies_vote_count_and_avg_rating = pd.DataFrame(ratings_df.groupby('movieId')['rating'].count())
    movies_vote_count_and_avg_rating['rating_average'] = ratings_df.groupby('movieId')['rating'].mean()
    m = movies_vote_count_and_avg_rating['rating'].quantile(0.9)
    qualified_movies = movies_vote_count_and_avg_rating.copy().loc[movies_vote_count_and_avg_rating['rating'] >= m]
    qualified_movies['score'] = imdb_weighted_rating(qualified_movies, m, C)
    qualified_movies = qualified_movies.sort_values('score', ascending=False).index.tolist()
    recommendations = [movie for movie in qualified_movies if
                       movie not in train_data[train_data['userId'] == user]['movieId']]
    return recommendations[:20]


if __name__ == '__main__':


    #Find the users with the highest number of ratings
    ratings_df = pd.read_csv('ratings.csv')
    ratings_matrix = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')
    grouped_by_user = ratings_df.groupby('userId')
    most_rating_users = grouped_by_user['rating'].count()
    most_rating_users = most_rating_users.sort_values(ascending=False).index.tolist()
    F1_score_list = []
    precision_list = []
    recall_list = []
    true_positive_list = []
    false_positive_list = []
    false_negative_list = []

    #for IMDB formula
    # C = ratings_df['rating'].mean()
    # movies_vote_count_and_avg_rating = pd.DataFrame(ratings_df.groupby('movieId')['rating'].count())
    # movies_vote_count_and_avg_rating['rating_average'] = ratings_df.groupby('movieId')['rating'].mean()
    # m = movies_vote_count_and_avg_rating['rating'].quantile(0.9)
    # qualified_movies = movies_vote_count_and_avg_rating.copy().loc[movies_vote_count_and_avg_rating['rating'] >= m]
    # qualified_movies['score'] = get_most_popular_movie(qualified_movies, m, C)
    # qualified_movies = qualified_movies.sort_values('score', ascending=False).index.tolist()
    # recommendations = [movie for movie in qualified_movies if
    #                    movie not in train_data[train_data['userId'] == user]['movieId']]

    #for Adjusted Cos sim
    # final_user_matrix, final_similarity_scores = get_similar_movies_adjusted_(user, train_matrix, top_n_users=20)
    # user_rated_movies = set(final_user_matrix.loc[user].dropna().index)
    # top_similar_user_ids = list(final_similarity_scores.keys())
    # similar_users_ratings = final_user_matrix.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')
    # similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all')
    # recommendations = weighted_recommendation(similar_users_ratings, final_similarity_scores, 20)

    #for Pearson Correlation
    # final_user_matrix, final_similarity_scores = get_similar_movies_pearson_(user, train_matrix, top_n_users=20)
    # user_rated_movies = set(final_user_matrix.loc[user].dropna().index)
    # top_similar_user_ids = list(final_similarity_scores.keys())
    # similar_users_ratings = final_user_matrix.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')
    # similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all')
    # recommendations = weighted_recommendation(similar_users_ratings, final_similarity_scores, 20)

    #for Cosine similarity
    # final_user_matrix, final_similarity_scores = get_similar_user_cosine(user, train_matrix, top_n_users=20)
    # user_rated_movies = set(final_user_matrix.loc[user].dropna().index)
    # top_similar_user_ids = list(final_similarity_scores.keys())
    # similar_users_ratings = final_user_matrix.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')
    # similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all')
    # recommendations = weighted_recommendation(similar_users_ratings, final_similarity_scores, 20)

    algorithm = {
        "Pearson correlation": get_similar_users_pearson, 
        "cosine similarity": get_similar_user_cosine,
        "adjusted cosine similarity": get_similar_users_adjusted, 
        "Most popular movies (IMDB weighted rating)": imdb_weighted_rating
    }

    for name, function in algorithm:

        for user in most_rating_users:
            timestamp_to_use = get_timestamp_for_target_user(ratings_df, user, 80)
            train_data, test_data = split_rating_train_test(ratings_df, timestamp_to_use)
            relevant_set = test_data[(test_data['userId'] == user) & (test_data['rating'] >= 4)]
            train_matrix = train_data.pivot_table(index='userId', columns='movieId', values='rating')
            

            # if len(train_data) >= 20 and len(relevant_set) != 0:
            if len(relevant_set) != 0:

                recommendations = get_movies(user, train_matrix, function, top_n=20)

                relevant_count = find_relevant(recommendations[:20], relevant_set, user)

                precision = calculate_precision(relevant_count, len(recommendations))
                recall = calculate_recall(relevant_count, len(relevant_set))

                if precision == 0 or recall == 0:
                    F1_score = 0
                else:
                    F1_score = calculate_F1_score(precision, recall)


                print(f"User ID:{user}")
                print(f"==================")
                print(f"Precision: {precision}")
                print(f"Recall: {recall}")
                print(f"F1_score: {F1_score}\n\n")
                true_positive_list.append(relevant_count)
                false_positive_list.append(len(recommendations) - relevant_count)
                false_negative_list.append(len(relevant_set) - relevant_count)
                precision_list.append(precision)
                recall_list.append(recall)
                F1_score_list.append(F1_score)

            else:
                print("Inadequate interactions\n")



        macro_precision = sum(precision_list) / len(precision_list)
        macro_recall = sum(recall_list) / len(recall_list)
        macro_f1 = sum(F1_score_list) / len(F1_score_list)

        sum_of_tp = sum(true_positive_list)
        sum_of_fp = sum(false_positive_list)
        sum_of_fn = sum(false_negative_list)


        micro_precision = calculate_precision(sum_of_tp, sum_of_tp + sum_of_fp)
        micro_recall = calculate_recall(sum_of_tp, sum_of_tp + sum_of_fn)
        micro_f1 = calculate_F1_score(micro_precision, micro_recall)

        print(f"Macro Precision of {algorithm}: {macro_precision}")
        print(f"Macro Recall of {algorithm}: {macro_recall}")
        print(f"Macro F1 score of {algorithm} : {macro_f1}\n\n")

        print(f"Micro Precision of {algorithm}: {micro_precision}")
        print(f"Micro Recall of {algorithm}: {micro_recall}")
        print(f"Micro F1 score of {algorithm} : {micro_f1}")

