def get_most_popular_movie(movie_vote_count_and_average_matrix, minimum_number_of_votes, mean_vote_of_all_movies):
    V = movie_vote_count_and_average_matrix['rating']
    R = movie_vote_count_and_average_matrix['rating_average']
    return ((V / (V+minimum_number_of_votes)) * R) + ((minimum_number_of_votes / (V+minimum_number_of_votes)) * mean_vote_of_all_movies)