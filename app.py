from flask import Flask, render_template, request
from cosine_similarity import get_similar_movies
from adjusted_cosine_similarity import get_similar_movies_adjusted
from pearson_correlation import get_similar_movies_pearson
import requests
import pandas as pd

app = Flask(__name__)
def load_movie():
    return pd.read_csv("dataset/movies.csv")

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

def show_movie_option():
    return load_movie()

@app.route("/", methods=["GET", "POST"])
def recommend_movie():
    movies_to_show = []
    movies_to_show_adjustedcs = []
    movies_to_show_pearson = []
    selected_movie_id = ''

    if request.method == "POST":
        selected_movie_id = int(request.form.get("movie"))  # Get selected movie from form
        if selected_movie_id:

            # Load datasets
            movie_dataset = load_movie()
            link_dataset = pd.read_csv("dataset/links.csv", dtype={"imdbId": str})
            link_dataset['tmdbId'] = link_dataset['tmdbId'].astype('Int64')
            rating_dataset = pd.read_csv("dataset/ratings.csv")

            relevant_movie = get_similar_movies(selected_movie_id, rating_dataset)
            relevent_movie_adjustedcs = get_similar_movies_adjusted(selected_movie_id, rating_dataset)
            relevant_movie_pearson = get_similar_movies_pearson(selected_movie_id, rating_dataset)

            # Merge datasets
            merged_df = pd.merge(movie_dataset, link_dataset[['movieId', 'tmdbId']], on='movieId')

            # You can add item-based recommendation logic here instead of just top 10
            filtered_movies = merged_df[merged_df['movieId'].isin(relevant_movie)].head(10)
            filtered_movies_adjusted = merged_df[merged_df['movieId'].isin(relevent_movie_adjustedcs)].head(10)
            filtered_movies_pearson = merged_df[merged_df['movieId'].isin(relevant_movie_pearson)].head(10)
            
            # Prepare movie data
            for _, row in filtered_movies.iterrows():
                image_url = get_tmdb_image(row["tmdbId"])
                movies_to_show.append({
                    "title": row["title"],
                    "genres": row["genres"],
                    "image_url": image_url
                })

            for _, row in filtered_movies_adjusted.iterrows():
                image_url = get_tmdb_image(row["tmdbId"])
                movies_to_show_adjustedcs.append({
                    "title": row["title"],
                    "genres": row["genres"],
                    "image_url": image_url
                })

            for _, row in filtered_movies_pearson.iterrows():
                image_url = get_tmdb_image(row["tmdbId"])
                movies_to_show_pearson.append({
                    "title": row["title"],
                    "genres": row["genres"],
                    "image_url": image_url
                })

    # For the dropdown, load list of movie titles
    movie_list = load_movie()[['movieId', 'title']].to_dict(orient='records')

    return render_template("index.html", movie_list=movie_list, movies=movies_to_show, movies_adjusted=movies_to_show_adjustedcs, movies_pearson=movies_to_show_pearson, select_recommend=selected_movie_id)


if __name__ == "__main__":
    app.run(debug=True)