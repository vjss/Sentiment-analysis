from flask import Flask, render_template, request
import joblib
import nltk
import string

nltk.download('stopwords')
from nltk.corpus import stopwords

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load('model/sentiment_model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')

# Clean input
def clean_text(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = text.split()
    stop_words = stopwords.words('english')
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = ''
    if request.method == 'POST':
        review = request.form['review']
        cleaned_review = clean_text(review)
        vectorized_review = vectorizer.transform([cleaned_review])
        result = model.predict(vectorized_review)[0]
        prediction = f"Sentiment: {result}"
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
