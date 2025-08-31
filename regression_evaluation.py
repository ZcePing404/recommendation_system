from cosine_similarity import get_similar_user_cosine
from adjusted_cosine_similarity import get_similar_users_adjusted
from pearson_correlation import get_similar_users_pearson
from general_functions import split_target_user_ratings, predict_ratings, calculate_rmse
import pandas as pd

ratings_df = pd.read_csv('dataset/ratings.csv')
ratings_matrix = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')
users = ratings_df.groupby('userId')['rating'].count().index.tolist()


similarity_methods = {
                    "Cosine similarity": get_similar_user_cosine,
                    "Adjusted Cosine Similarity": get_similar_users_adjusted,
                    "Pearson correlation" : get_similar_users_pearson,
                }


k_values = [5, 10, 20, 30, 50]
results = {k: {algorithm_name: [] for algorithm_name in similarity_methods} for k in k_values}


for method_name, similarity_func in similarity_methods.items():
    print(f" {method_name}")
    print( "======================================")
    print( " k ||          Average RMSE         ||")
    print( "   ||                               ||")
    print( "---||-------------------------------||")

    for k in k_values:

        for selected_user_id in users:
            train_matrix, test_ratings = split_target_user_ratings(ratings_matrix, selected_user_id)
            test_movies = test_ratings.index.tolist()
            # Get similarity matrix and scores
            user_matrix, similarity_scores = similarity_func(selected_user_id, train_matrix, top_n_users=k)
            
            # Predict ratings
            predicted_ratings = predict_ratings(user_matrix, selected_user_id, test_movies, similarity_scores)
            
            # Calculate RMSE
            rmse_score = calculate_rmse(predicted_ratings, test_ratings)
        

            # Store in dictionary
            results[k][method_name].append(rmse_score)

        average_rmse = sum(results[k][method_name]) / len(results[k][method_name])
        print(f"{k:-2d} || {average_rmse:-.4f} (tested on {len(results[k][method_name]):-4d} users) ||")

    print("\n\n\n")


        

