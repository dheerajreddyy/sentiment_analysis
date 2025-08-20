# app.py
import pandas as pd
from flask import Flask, request, render_template, jsonify
import joblib
import nltk
from nltk.tokenize import word_tokenize

nltk.download('punkt')

app = Flask(__name__)

# Load the model and vectorizer
model = joblib.load('svm_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Load positive and negative words
positive_words = pd.read_csv(r"C:\Users\dheer\Dropbox\My PC (LAPTOP-FN1E05K4)\Downloads\telugu_sentiment_analysis\positive_word.csv")
negative_words = pd.read_csv(r"C:\Users\dheer\Dropbox\My PC (LAPTOP-FN1E05K4)\Downloads\telugu_sentiment_analysis\negative_word.csv")
positive_words = positive_words['positive'].tolist()
negative_words = negative_words['negative'].tolist()

# Function to predict sentiment using SVM model
def svm_predict_sentiment(word, positive_words, negative_words):
    if word in positive_words:
        return 'Positive'
    elif word in negative_words:
        return 'Negative'
    else:
        return 'Unknown'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    input_text = request.form['text']
    words = word_tokenize(input_text)

    # Predict sentiment for each word in the input text
    sentiments = []
    for word in words:
        sentiment_svm = svm_predict_sentiment(word, positive_words, negative_words)
        sentiments.append({'word': word, 'svm': sentiment_svm})

    # Count positive and negative sentiments
    positive_count = sum(1 for sentiment in sentiments if sentiment['svm'] == 'Positive')
    negative_count = sum(1 for sentiment in sentiments if sentiment['svm'] == 'Negative')

    # Determine overall sentiment based on counts
    if positive_count > negative_count:
        overall_sentiment = 'Positive'
    elif negative_count > positive_count:
        overall_sentiment = 'Negative'
    else:
        overall_sentiment = 'Neutral'

    # Return JSON response with overall sentiment
    return jsonify({'overall_sentiment': overall_sentiment})

if __name__ == '__main__':
    app.run(debug=True)
