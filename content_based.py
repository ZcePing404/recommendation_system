import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def recommend_based_genres(selected_movie_id, movies, top_n=10):
    if selected_movie_id not in movies['movieId'].values:
        return pd.DataFrame()
    
    movie_df = movies.copy().reset_index(drop=True) #reset index to prevent bug
    movie_df['genres_cleaned'] = movie_df['genres'].str.replace('|', ' ', regex=False)

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movie_df['genres_cleaned'])
    # Step 2: Compute cosine similarity between all movies
    content_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)

    idx = movie_df[movie_df['movieId'] == selected_movie_id].index[0]

    sim_scores = list(enumerate(content_similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    similar_movie_indices = [i[0] for i in sim_scores]

    print(movie_df.iloc[similar_movie_indices][['movieId']])
    return movie_df.iloc[similar_movie_indices][['movieId']]