from flask import Flask, render_template, request
from cosine_similarity import get_similar_movies
from adjusted_cosine_similarity import get_similar_movies_adjusted
from adjusted_cosine_similarity import get_similar_movies_adjusted_content
from pearson_correlation import get_similar_movies_pearson
import matplotlib.pyplot as plt
import seaborn as sns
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

    # Remove movies with fewer than 50 ratings
    movie_counts = cleaned_rating_df['movieId'].value_counts()
    valid_movie_ids = movie_counts[movie_counts >= 50].index
    cleaned_rating_df = cleaned_rating_df[cleaned_rating_df['movieId'].isin(valid_movie_ids)]

    # filter movies and links again to match cleaned ratings
    cleaned_movie_df = cleaned_movie_df[cleaned_movie_df['movieId'].isin(valid_movie_ids)]
    cleaned_link_df = cleaned_link_df[cleaned_link_df['movieId'].isin(valid_movie_ids)]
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

@app.route("/", methods=["GET", "POST"])
def recommend_movie():
    movies_to_show = []
    movies_to_show_adjustedcs = []
    movies_to_show_pearson = []
    selected_movie_id = ''

    if request.method == "POST":
        selected_movie_id = int(request.form.get("movie"))  # Get selected movie from form
        if selected_movie_id:

            # movie_counts = rating_dataset['movieId'].value_counts().sort_values(ascending=False)
            # movie_counts_sorted = movie_counts.sort_values(ascending=False)
            # movie_counts_df = movie_counts_sorted.reset_index()
            # movie_counts_df.columns = ['movieId', 'rating_count']
            # movie_counts_df.to_csv("output/movie_rating_counts.csv", index=False)
            # bins = [1, 2, 50, 100, 200, movie_counts.max()]

            # plt.figure()
            # plt.hist(movie_counts, bins=bins)
            # plt.xlabel('Number of Ratings per Movie')
            # plt.ylabel('Number of Movies')
            # plt.title('Distribution of Movie Rating Counts')
            # plt.xticks(bins)
            # plt.tight_layout()
            # plt.show()

            relevant_movie = get_similar_movies(selected_movie_id, rating_df)
            relevent_movie_adjustedcs = get_similar_movies_adjusted_content(selected_movie_id, rating_df, movie_df)
            relevant_movie_pearson = get_similar_movies_pearson(selected_movie_id, rating_df)

            # Merge datasets
            merged_df = pd.merge(movie_df, link_df[['movieId', 'tmdbId']], on='movieId')

            # Filter top 10 movie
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
    movie_list = movie_df[['movieId', 'title']].to_dict(orient='records')

    return render_template("index.html", movie_list=movie_list, movies=movies_to_show, movies_adjusted=movies_to_show_adjustedcs, movies_pearson=movies_to_show_pearson, select_recommend=selected_movie_id)


if __name__ == "__main__":
    app.run(debug=True)