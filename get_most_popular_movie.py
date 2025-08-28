import pandas as pd

def imdb_weighted_rating(movie_vote_count_and_average_matrix, minimum_number_of_votes, mean_vote_of_all_movies):
    V = movie_vote_count_and_average_matrix['rating']
    R = movie_vote_count_and_average_matrix['rating_average']
    return ((V / (V+minimum_number_of_votes)) * R) + ((minimum_number_of_votes / (V+minimum_number_of_votes)) * mean_vote_of_all_movies)


def get_most_popular_movies(ratings_df, top_n=20):
    C = ratings_df['rating'].mean()
    movies_vote_count_and_avg_rating = pd.DataFrame(ratings_df.groupby('movieId')['rating'].count())
    movies_vote_count_and_avg_rating['rating_average'] = ratings_df.groupby('movieId')['rating'].mean()
    m = movies_vote_count_and_avg_rating['rating'].quantile(0.9)
    qualified_movies = movies_vote_count_and_avg_rating.copy().loc[movies_vote_count_and_avg_rating['rating'] >= m]
    qualified_movies['score'] = imdb_weighted_rating(qualified_movies, m, C)
    recommendations = qualified_movies.sort_values('score', ascending=False).index.tolist()

    return recommendations[:top_n]