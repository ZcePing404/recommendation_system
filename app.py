from flask import Flask, render_template, request
from adjusted_cosine_similarity import get_similar_users_adjusted
from get_most_popular_movie import get_most_popular_movies
from general_functions import weighted_recommendation
import requests
import pandas as pd

app = Flask(__name__)

def load_movie():
    movie_dataset = pd.read_csv("dataset/movies.csv").copy()
    link_dataset = pd.read_csv("dataset/links.csv", dtype={"imdbId": str}).copy()
    link_dataset['tmdbId'] = link_dataset['tmdbId'].astype('Int64')
    rating_dataset = pd.read_csv("dataset/ratings.csv").copy()
    return movie_dataset, link_dataset, rating_dataset

def clean_data(movie_dataset, link_dataset, rating_dataset):
    # Drop rows with null tmdbId and get their movieIds
    null_tmdb_ids = set(link_dataset[link_dataset['tmdbId'].isna()]['movieId'])

    # Remove rows in all datasets with null tmdbId
    cleaned_link_df = link_dataset.dropna(subset=['tmdbId'])
    cleaned_movie_df = movie_dataset[~movie_dataset['movieId'].isin(null_tmdb_ids)]
    cleaned_rating_df = rating_dataset[~rating_dataset['movieId'].isin(null_tmdb_ids)]

    return cleaned_movie_df, cleaned_link_df, cleaned_rating_df

def get_tmdb_image(tmdb_id):
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}/images"

    headers = {
        "accept": "application/json",
        "Authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.eyJhdWQiOiIyNzg3MzQ0ZThkYmI5OWMwNTIzNzFjNzE0ZmZjMThkMCIsIm5iZiI6MTc1MTcyMzEwMS45NTksInN1YiI6IjY4NjkyYzVkYTVhOTM3MGNlMzEwMzAzZiIsInNjb3BlcyI6WyJhcGlfcmVhZCJdLCJ2ZXJzaW9uIjoxfQ.M9nin8onBcuqqsZhNFMgoC4IO7DA1ThTflKhKevwplQ"
    }

    response = requests.get(url, headers=headers)
    if response.status_code != 200:
        return None
    data = response.json()
    
    posters = data.get("posters", [])[0]["file_path"]

    return f"https://image.tmdb.org/t/p/w500{posters}"



## GLOBAL VARIABLE ##
# Load datasets
movie_dataset, link_dataset, rating_dataset = load_movie()
#Retrieve cleaned data
movie_df, link_df, rating_df = clean_data(movie_dataset, link_dataset, rating_dataset)

def get_user_watched_movies(user_id, limit=12):
    """
    Return a list of dicts containing movies the user has rated before.
    Each dict: {title, genres, image_url, rating}
    """
    try:
        user_id = int(user_id)
    except Exception:
        return []

    user_ratings = rating_df[rating_df['userId'] == user_id].copy()
    if user_ratings.empty:
        return []
    print(user_ratings)
    # sort by timestamp (most latest first)
    if 'timestamp' in user_ratings.columns:
        try:
            user_ratings = user_ratings.sort_values('timestamp', ascending=True)
        except Exception:
            user_ratings = user_ratings
    merged = pd.merge(user_ratings, movie_df, on='movieId', how='left')
    merged = pd.merge(merged, link_df[['movieId', 'tmdbId']], on='movieId', how='left')
    print(merged)
    watched = []
    for _, row in merged.head(limit).iterrows():
        tmdb_id = row.get('tmdbId')
        image_url = get_tmdb_image(tmdb_id)
        watched.append({
            "title": row.get("title"),
            "genres": row.get("genres"),
            "image_url": image_url,
            "rating": row.get("rating")
        })
    return watched

@app.route("/", methods=["GET", "POST"])
def recommend_movie():
    movies_to_show = []
    movies_to_show_most_popular = []
    movies_watched = []
    selected_user_id = ''
    is_collab = 1

    # Group by userId
    user_list = rating_df.groupby('userId')['movieId']

    if request.method == "POST":
        selected_user = request.form.get("user") # Get selected movie from form

        if not selected_user:
            selected_user_id = ''
            movies_to_show = []
            movies_to_show_most_popular = []
            movies_watched = []
            is_collab = 1
        else:
            selected_user_id = int(selected_user)

        if selected_user_id:
            # Build watched list (simple display of ratings user already made)
            movies_watched = get_user_watched_movies(selected_user_id, limit=15)

            # count the user rated movie
            user_rated_count = user_list.count()

            # Get the number of ratings for the selected movie
            selected_user_rating_count = user_rated_count.get(selected_user_id, 0)  # default to 0 if not found

            if selected_user_rating_count >= 15:   # Use collaborative filtering
    

                ratings_matrix = rating_df.pivot_table(index='userId', columns='movieId', values='rating')

                final_user_matrix, final_similarity_scores = get_similar_users_adjusted(selected_user_id, ratings_matrix)

                user_rated_movies = set(final_user_matrix.loc[selected_user_id].dropna().index)
                top_similar_user_ids = list(final_similarity_scores.keys())

                # Keep only similar users' ratings, drop movies already seen by target user
                similar_users_ratings = final_user_matrix.loc[top_similar_user_ids].drop(columns=user_rated_movies, errors='ignore')

                # Drop columns where none of the similar users rated
                similar_users_ratings = similar_users_ratings.dropna(axis=1, how='all') 
                
                recommended_movies = weighted_recommendation(similar_users_ratings, final_similarity_scores, 20)

                print("Weighted recommendations: ", recommended_movies)
                print("\n\n")
                
                # Merge datasets
                merged_df = pd.merge(movie_df, link_df[['movieId', 'tmdbId']], on='movieId')

                # Filter top 10 movie
                filtered_movies = merged_df[merged_df['movieId'].isin(recommended_movies)].head(12)
                print(filtered_movies)
                # Prepare movie data
                for _, row in filtered_movies.iterrows():
                    image_url = get_tmdb_image(row["tmdbId"])
                    movies_to_show.append({
                        "title": row["title"],
                        "genres": row["genres"],
                        "image_url": image_url
                    })

            else:
                most_popular_movies = get_most_popular_movies(rating_df)

                # Merge datasets
                merged_df = pd.merge(movie_df, link_df[['movieId', 'tmdbId']], on='movieId')

                # Filter top 10 movie
                filtered_movies = merged_df[merged_df['movieId'].isin(most_popular_movies)].head(12)
                

                for _, row in filtered_movies.iterrows():
                    image_url = get_tmdb_image(row["tmdbId"])
                    movies_to_show_most_popular.append({
                        "title": row["title"],
                        "genres": row["genres"],
                        "image_url": image_url
                    })
                
                is_collab = 0
                
            
    # For the dropdown, load list of movie titles
    user_list = rating_df['userId'].unique().tolist()

    return render_template("index.html", user_list = user_list, is_collab = is_collab, select_recommend = selected_user_id, movies = movies_to_show, movies_most_popular = movies_to_show_most_popular, movies_watched = movies_watched)


if __name__ == "__main__":
    app.run(debug=True)