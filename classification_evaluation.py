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

    final_user_matrix, final_similarity_scores = algorithm(user, train_matrix, top_n)
    user_rated_movies = set(final_user_matrix.loc[user].dropna().index)
    top_similar_user_ids = list(final_similarity_scores.keys())
    similar_users_ratings = final_user_matrix.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')
    similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all')
    recommendations = weighted_recommendation(similar_users_ratings, final_similarity_scores)

    return recommendations


def get_most_popular_movies(ratings_df, train_data, user, top_n=20):
    C = ratings_df['rating'].mean()
    movies_vote_count_and_avg_rating = pd.DataFrame(ratings_df.groupby('movieId')['rating'].count())
    movies_vote_count_and_avg_rating['rating_average'] = ratings_df.groupby('movieId')['rating'].mean()
    m = movies_vote_count_and_avg_rating['rating'].quantile(0.9)
    qualified_movies = movies_vote_count_and_avg_rating.copy().loc[movies_vote_count_and_avg_rating['rating'] >= m]
    qualified_movies['score'] = imdb_weighted_rating(qualified_movies, m, C)
    qualified_movies = qualified_movies.sort_values('score', ascending=False).index.tolist()
    recommendations = [movie for movie in qualified_movies if
                       movie not in train_data[train_data['userId'] == user]['movieId']]
    return recommendations[:top_n]


if __name__ == '__main__':

    ratings_df = pd.read_csv('dataset/ratings.csv')
    ratings_matrix = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')
    grouped_by_user = ratings_df.groupby('userId')
    most_rating_users = grouped_by_user['rating'].count()
    most_rating_users = most_rating_users.sort_values(ascending=False).index.tolist()
    

    algorithm = {
        "Pearson correlation": get_similar_users_pearson, 
        "cosine similarity": get_similar_user_cosine,
        "adjusted cosine similarity": get_similar_users_adjusted, 
        "Most popular (IMDB weighted ratings)": get_most_popular_movies
    }

    k_values = [5, 10, 20, 30, 50]

    

    for name, function in algorithm.items():
        print(f" {name}")
        print("===============================")
        print( " k || Macro Precision  || Macro Recall || Macro F1 || Micro Precision || Micro Recall || Micro F1 score ||")
        print( "   ||                  ||              ||          ||                 ||              ||                ||")
        print( "---||------------------||--------------||----------||-----------------||--------------||----------------||")

        for k in k_values:
            F1_score_list = []
            precision_list = []
            recall_list = []
            true_positive_list = []
            false_positive_list = []
            false_negative_list = []

            for user in most_rating_users:
                timestamp_to_use = get_timestamp_for_target_user(ratings_df, user, 80)
                train_data, test_data = split_rating_train_test(ratings_df, timestamp_to_use)
                relevant_set = test_data[(test_data['userId'] == user) & (test_data['rating'] >= 4)]
                train_matrix = train_data.pivot_table(index='userId', columns='movieId', values='rating')
                
                if len(relevant_set) != 0:

                    if name == "Most popular (IMDB weighted ratings)":
                        recommedations = function(ratings_df, train_data, user, top_n=20)
                    else:
                        recommendations = get_movies(user, train_matrix, function, k)

                    relevant_count = find_relevant(recommendations, relevant_set, user)

                    precision = calculate_precision(relevant_count, len(recommendations))
                    recall = calculate_recall(relevant_count, len(relevant_set))

                    if precision == 0 or recall == 0:
                        F1_score = 0
                    else:
                        F1_score = calculate_F1_score(precision, recall)

                    true_positive_list.append(relevant_count)
                    false_positive_list.append(len(recommendations) - relevant_count)
                    false_negative_list.append(len(relevant_set) - relevant_count)
                    precision_list.append(precision)
                    recall_list.append(recall)
                    F1_score_list.append(F1_score)


            macro_precision = sum(precision_list) / len(precision_list)
            macro_recall = sum(recall_list) / len(recall_list)
            macro_f1 = sum(F1_score_list) / len(F1_score_list)

            sum_of_tp = sum(true_positive_list)
            sum_of_fp = sum(false_positive_list)
            sum_of_fn = sum(false_negative_list)


            micro_precision = calculate_precision(sum_of_tp, sum_of_tp + sum_of_fp)
            micro_recall = calculate_recall(sum_of_tp, sum_of_tp + sum_of_fn)
            micro_f1 = calculate_F1_score(micro_precision, micro_recall)
            
            
            print(f"{k:-2d} ||           {macro_precision:-.4f} ||       {macro_recall:-.4f} ||   {macro_f1:-.4f} ||          {micro_precision:-.4f} ||       {micro_recall:-.4f} ||         {micro_f1:-.4f} ||")
            print( "---||------------------||--------------||----------||-----------------||--------------||----------------||")

        print("\n\n\n")

