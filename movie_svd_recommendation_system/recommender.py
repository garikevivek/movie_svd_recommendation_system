"""
Movie recommendation engine using low-rank SVD on a user-item ratings matrix.
This educational implementation is intentionally small and transparent so it can be
explained in the accompanying APA report.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

class MovieRecommender:
    def __init__(self, ratings_path="data/ratings.csv", movies_path="data/movies.csv", n_components=3):
        self.ratings_path = ratings_path
        self.movies_path = movies_path
        self.n_components = n_components
        self.movies = pd.read_csv(movies_path)
        self.ratings = pd.read_csv(ratings_path)
        self._fit()

    def _fit(self):
        # Create user-item matrix. Missing ratings are temporarily filled with zero.
        self.matrix = self.ratings.pivot_table(index="userId", columns="movieId", values="rating")
        self.user_means = self.matrix.mean(axis=1)
        centered = self.matrix.sub(self.user_means, axis=0).fillna(0)
        n_components = min(self.n_components, min(centered.shape) - 1)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        user_factors = self.svd.fit_transform(centered)
        item_factors = self.svd.components_
        reconstructed = np.dot(user_factors, item_factors)
        self.predictions = pd.DataFrame(reconstructed, index=centered.index, columns=centered.columns)
        self.predictions = self.predictions.add(self.user_means, axis=0).clip(0.5, 5.0)
        self.item_similarity = pd.DataFrame(
            cosine_similarity(item_factors.T), index=centered.columns, columns=centered.columns
        )

    def recommend_for_user(self, user_id:int, top_n:int=5, genre_filter:str=""):
        if user_id not in self.predictions.index:
            return []
        seen = set(self.matrix.loc[user_id].dropna().index)
        scores = self.predictions.loc[user_id].drop(labels=list(seen), errors="ignore").sort_values(ascending=False)
        rows = []
        for movie_id, score in scores.items():
            movie = self.movies[self.movies.movieId == movie_id].iloc[0]
            if genre_filter and genre_filter.lower() not in movie.genres.lower():
                continue
            label = "Strong match" if score >= 4.25 else "Good match" if score >= 3.5 else "Fair match"
            explanation = f"Recommended because users with similar rating patterns liked movies in {movie.genres.replace('|', ', ')}."
            rows.append({"title": movie.title, "genres": movie.genres, "predicted_rating": round(float(score), 2), "match": label, "why": explanation})
            if len(rows) >= top_n:
                break
        return rows

    def similar_movies(self, title_query:str, top_n:int=5):
        matched = self.movies[self.movies.title.str.contains(title_query, case=False, na=False)]
        if matched.empty:
            return []
        movie_id = int(matched.iloc[0].movieId)
        sims = self.item_similarity[movie_id].drop(index=movie_id).sort_values(ascending=False)
        rows = []
        for mid, score in sims.head(top_n).items():
            movie = self.movies[self.movies.movieId == mid].iloc[0]
            rows.append({"title": movie.title, "genres": movie.genres, "similarity": round(float(score), 3), "why": "Based on similarity in the latent SVD movie-factor space."})
        return rows

if __name__ == "__main__":
    model = MovieRecommender()
    print(model.recommend_for_user(1, top_n=5))
    print(model.similar_movies("Toy Story", top_n=5))
