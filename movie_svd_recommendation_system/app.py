from flask import Flask, render_template, request
from recommender import MovieRecommender

app = Flask(__name__)
model = MovieRecommender()

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    similar = []
    message = ""
    if request.method == "POST":
        mode = request.form.get("mode", "user")
        top_n = int(request.form.get("top_n", 5))
        if mode == "user":
            user_id = int(request.form.get("user_id", 1))
            genre = request.form.get("genre", "").strip()
            recommendations = model.recommend_for_user(user_id, top_n=top_n, genre_filter=genre)
            if not recommendations:
                message = "No personalized results were found. Try a known user ID from 1 to 8 or remove the genre filter."
        else:
            title = request.form.get("title", "Toy Story")
            similar = model.similar_movies(title, top_n=top_n)
            if not similar:
                message = "No movie matched that title. Try Toy Story, Heat, Casino, or Apollo 13."
    return render_template("index.html", recommendations=recommendations, similar=similar, message=message)

if __name__ == "__main__":
    app.run(debug=True)
