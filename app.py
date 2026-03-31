from flask import Flask, render_template, request, jsonify
import pandas as pd
import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords

# Initialize Flask
app = Flask(__name__)

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load dataset
data = pd.read_csv("dataset.csv")
data = data.fillna("")

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Preprocess dataset
data['Processed_Question'] = data['Question'].apply(preprocess)

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
question_vectors = vectorizer.fit_transform(data['Processed_Question'])

# Chatbot response function
def chatbot_response(user_input):
    user_input = preprocess(user_input)
    user_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vector, question_vectors)
    best_match_index = similarity.argmax()
    best_score = similarity[0][best_match_index]

    if best_score < 0.05:
        return "Sorry, I couldn't understand your question. Please try again."
    else:
        return data['Answer'][best_match_index]

# Route for homepage
@app.route("/")
def home():
    return render_template("index.html")

# Route for chatbot API
@app.route("/get_response", methods=["POST"])
def get_response():
    user_input = request.json["message"]
    response = chatbot_response(user_input)
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)
