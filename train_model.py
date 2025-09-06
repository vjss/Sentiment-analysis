import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# Download NLTK stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_csv(f'C:\Users\bhoit\Downloads\sentiment-analysis-project (1)\sentiment-analysis-project\reviews.csv')


# Clean dataset by removing rows with missing values
df = df.dropna()

# Clean text data (removes stopwords and non-alphabetic characters)
def clean_text(text):
    stop_words = set(stopwords.words('english'))
    text = ''.join([char for char in text if char.isalpha() or char.isspace()])
    text = ' '.join([word for word in text.split() if word.lower() not in stop_words])
    return text

# Apply text cleaning to the 'Review' column
df['Review'] = df['Review'].apply(clean_text)

# Split data into features (X) and labels (y)
X = df['Review']
y = df['Sentiment']

# Convert text to numeric features using CountVectorizer
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)

# Save the model and vectorizer to files
with open('f:/sentiment-analysis-project/model.pkl', 'wb') as model_file:
    pickle.dump(model, model_file)

with open('f:/sentiment-analysis-project/vectorizer.pkl', 'wb') as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("Model training complete. Files saved!")
