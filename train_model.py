import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import joblib
import nltk
from nltk.tokenize import word_tokenize

nltk.download('punkt')

# Assuming you have sentiment scores from SentiWordNet for Telugu words
# Replace with your actual SentiWordNet data
sentiwordnet_scores = {
    'ఉత్తమమైన': (0.6, 0.1),   # Example: positive score 0.6, negative score 0.1
    'హానికరమైన': (0.1, 0.7),  # Example: positive score 0.1, negative score 0.7
    # Add more words and their sentiment scores as needed
}

# Load the example lists of positive and negative words
positive_words = pd.read_csv(r"C:\Users\dheer\Dropbox\My PC (LAPTOP-FN1E05K4)\Downloads\words1\positive_word.csv")
negative_words = pd.read_csv(r"C:\Users\dheer\Dropbox\My PC (LAPTOP-FN1E05K4)\Downloads\words1\negative_word.csv")

# Convert the DataFrames to lists of words
positive_words = positive_words['positive'].tolist()
negative_words = negative_words['negative'].tolist()

# Combine the positive and negative words into a single list
data = positive_words + negative_words

# Create labels for the data (1 for positive, 0 for negative)
labels = [1] * len(positive_words) + [0] * len(negative_words)

# Print data distribution
print(f"Number of positive words: {len(positive_words)}")
print(f"Number of negative words: {len(negative_words)}")

# Function to predict sentiment using SentiWordNet scores
def predict_sentiment_sentiwordnet(word):
    if word in sentiwordnet_scores:
        pos_score, neg_score = sentiwordnet_scores[word]
        if pos_score > neg_score:
            return 'Positive'
        elif neg_score > pos_score:
            return 'Negative'
        else:
            return 'Neutral'
    else:
        return 'Unknown'

# Function to predict sentiment using SVM model
def svm_predict_sentiment(word, vectorizer, model):
    word_vector = vectorizer.transform([word])
    prediction = model.predict(word_vector)
    return 'Positive' if prediction[0] == 1 else 'Negative'

# Example input text
input_text = "పీడక"

# Tokenize input text into words
words = word_tokenize(input_text)

# Vectorize the data using TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data)
y = labels

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the classifier using SVM
model = SVC()
model.fit(X_train, y_train)

# Save the model and vectorizer
joblib.dump(model, 'svm_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')

# Load the model and vectorizer (for demonstration purposes)
model = joblib.load('svm_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Print header for sentiment predictions
print(f"{'Word':<20} {'SentiWordNet':<15} {'SVM':<15}")

# Predict sentiment for each word in the input text
for word in words:
    sentiment_sentiwordnet = predict_sentiment_sentiwordnet(word)
    sentiment_svm = svm_predict_sentiment(word, vectorizer, model)
    print(f"{word:<20} {sentiment_sentiwordnet:<15} {sentiment_svm:<15}")

# Determine overall sentiment
positive_count = 0
negative_count = 0

for word in words:
    sentiment = predict_sentiment_sentiwordnet(word)
    if sentiment == 'Positive':
        positive_count += 1
    elif sentiment == 'Negative':
        negative_count += 1

if positive_count > negative_count:
    overall_sentiment = 'Positive'
elif negative_count > positive_count:
    overall_sentiment = 'Negative'
else:
    overall_sentiment = 'Neutral'

print(f"Overall Sentiment: {overall_sentiment}")
