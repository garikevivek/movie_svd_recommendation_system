# Transparent Movie Recommender

GitHub repository URL to submit: https://github.com/<your-username>/movie-svd-recommendation-system

This project implements a small movie recommendation system using collaborative filtering with Singular Value Decomposition (SVD). It includes a Flask web GUI, a top-N personalized recommender, a similar-movie search mode, simple explanation text, and a genre filter.

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open the local URL printed by Flask, usually http://127.0.0.1:5000/.

## What was changed from the inspiration tutorials

The assignment system was inspired by public examples of movie recommenders based on SVD and Flask, but this version adds: 

1. A transparent explanation column for every recommendation.
2. A genre filter for personalized recommendations.
3. A similar-movie search mode that does not require a user ID.
4. A lightweight local dataset so the app can run without downloading external files.
5. Responsible AI notes in the report and interface language that reminds users recommendations are estimates, not commands.

## Files

- `app.py`: Flask application and routing.
- `recommender.py`: SVD recommendation logic.
- `templates/index.html`: GUI page.
- `data/movies.csv`: sample movie catalog.
- `data/ratings.csv`: sample ratings matrix.
- `requirements.txt`: Python dependencies.
