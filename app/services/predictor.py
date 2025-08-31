import re 
import nltk
from nltk.stem.porter import PorterStemmer
from ..models.model_loader import model, vectorizer
from nltk.corpus import stopwords
nltk.download('stopwords')

def preprocess_text(text: str , stopwords: set ):
    ps = PorterStemmer()

    review = re.sub('[^a-zA-Z]', ' ', text)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in stopwords]
    return ' '.join(review)


def predict_sentiment(review: str):
    stop_word = stopwords.words('english')
    custom_stopword = stop_word.copy()
    custom_stopword = set(stop_word)
    custom_stopword.discard('not')

    processed = preprocess_text(review, custom_stopword)

    vector=vectorizer.transform([processed]).toarray()

    prediction=model.predict(vector)[0]
    prob=model.predict_proba(vector).max()

    sentiment='positive' if prediction ==1 else 'negative'

    return sentiment, float(prob)
