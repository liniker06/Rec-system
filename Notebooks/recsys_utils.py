import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Popular
def recommend_popular(df, top_n=5):
    popular_movies = (
        df[df['implicit'] == 1]
        .groupby('movieId')
        .size()
        .reset_index(name='popularity')
        .sort_values('popularity', ascending=False)
        .head(top_n)
    )
    return popular_movies['movieId'].tolist()

# Content-Based
def build_content_matrix(movies):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim


def recommend_content(movies, cosine_sim, movie_id, top_n=5):
    idx_list = movies.index[movies['movieId'] == movie_id].tolist()
    if not idx_list:
        return pd.DataFrame(columns=['title', 'genres'])
    idx = idx_list[0]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n + 1]
    movie_indices = [i[0] for i in sim_scores]
    return movies.iloc[movie_indices][['title', 'genres']]


# Item-Based CF
def build_item_similarity(df):
    user_movie_matrix = df.pivot(index='user_idx', columns='movie_idx', values='rating').fillna(0)
    item_sim = cosine_similarity(user_movie_matrix.T)
    return item_sim

def recommend_item_cf(df, item_sim, movie_idx, top_n=5):
    sim_scores = list(enumerate(item_sim[movie_idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    return df['movieId'].iloc[movie_indices].tolist()

# Hybrid (CF + Popular)
def hybrid_recommend(user_idx, df, item_sim, top_n=5):
    cf_recs = recommend_item_cf(df, item_sim, df[df['user_idx'] == user_idx].movie_idx.values[0], top_n)
    popular_recs = recommend_popular(df, top_n)

    n_cf = round(0.7 * top_n)
    n_pop = top_n - n_cf

    hybrid_recs = cf_recs[:n_cf] + popular_recs[:n_pop]
    return hybrid_recs

# Two-Tower
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def init_two_tower_embeddings(df, embedding_size=50):
    global user_emb, movie_emb
    user_emb = np.random.rand(df['user_idx'].nunique(), embedding_size)
    movie_emb = np.random.rand(df['movieId'].nunique(), embedding_size)

def recommend_two_tower(user_idx, top_n=5):
    user_embedding = user_emb[user_idx]
    movie_scores = cosine_similarity([user_embedding], movie_emb)
    movie_indices = movie_scores[0].argsort()[-top_n:][::-1]
    movie_ids = df['movieId'].drop_duplicates().iloc[movie_indices].tolist()
    return movie_ids

