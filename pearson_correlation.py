import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


def get_similar_movies_pearson(selected_movie_id, ratings_df, top_n=10):
    # Create user-movie matrix
    ratings_matrix = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')
    # Count of ratings per movie
    ratings_count = ratings_df.groupby('movieId')['rating'].count().to_frame(name='num_ratings')
    # Compute Pearson correlation with selected movie, handling missing users
    target_ratings = ratings_matrix[selected_movie_id]
    # Compute correlation with all other movies
    similar_to_selected = ratings_matrix.corrwith(target_ratings)
    # Create DataFrame and drop NaNs
    corr_movies = pd.DataFrame(similar_to_selected, columns=['correlation'])
    corr_movies.dropna(inplace=True)
    # Check and Drop the overlapping column before joining
    if 'rating' in corr_movies.columns:
        corr_movies = corr_movies.drop(columns=['rating'])
    # Join with number of ratings
    corr_movies = corr_movies.join(ratings_count)
    # Filter movies with sufficient number of ratings
    # filtered = corr_movies[corr_movies['num_ratings'] > 50]
    
    # Return top N most correlated movies
    return list(corr_movies.sort_values('correlation', ascending=False).head(top_n+1).index)[1:top_n+1]

    #return filtered.sort_values('correlation', ascending=False).head(top_n)
    #this dataframe contains the correlation values