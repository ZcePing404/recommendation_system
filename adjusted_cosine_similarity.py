import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

def get_similar_movies_adjusted(movie_id, ratings_df, top_n=10):

    ratings_matrix = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')
    user_mean = ratings_matrix.mean(axis=1) #calculate mean rating per user (row)
    ratings_adjusted = ratings_matrix.sub(user_mean, axis=0) #subtract mean rating from each user's ratings (column)
    ratings_filled = ratings_adjusted.fillna(0)
    item_similarity = cosine_similarity(ratings_filled.T) # need to transpose because cosine_similarity compares rows (movie)
    item_similarity_df = pd.DataFrame(item_similarity, index=ratings_filled.columns, columns=ratings_filled.columns) #create tables filled with cosine similarity 
    if movie_id not in item_similarity_df:
        return []
    similar_scores = item_similarity_df[movie_id].sort_values(ascending=False)[1:top_n+1] # get the movie row and select top N similar movies
    return list(similar_scores.index)

def get_similar_movies_adjusted_content(movie_id, ratings_df, movies_df, top_n=10, alpha=0.5):
    # Collaborative filtering part (samae as above one)
    ratings_matrix = ratings_df.pivot_table(index='userId', columns='movieId', values='rating')
    user_mean = ratings_matrix.mean(axis=1)
    ratings_adjusted = ratings_matrix.sub(user_mean, axis=0)
    ratings_filled = ratings_adjusted.fillna(0)
    item_similarity = cosine_similarity(ratings_filled.T)
    item_similarity_df = pd.DataFrame(item_similarity, index=ratings_filled.columns, columns=ratings_filled.columns)

    # Content-based part
    tfidf = TfidfVectorizer(stop_words='english') #convert to Numerical representation
    tfidf_matrix = tfidf.fit_transform(movies_df['genres'].fillna(''))
    content_similarity = cosine_similarity(tfidf_matrix)
    content_df = pd.DataFrame(content_similarity, index=movies_df['movieId'], columns=movies_df['movieId'])

    # Combine boTh collab and content 
    combined_df = alpha * item_similarity_df + (1 - alpha) * content_df

    if movie_id not in combined_df:
        return []
    similar_scores = combined_df[movie_id].sort_values(ascending=False)[1:top_n+1]
    return list(similar_scores.index)