# Emotion Detection using Machine Learning

A text classifier that predicts one of six emotions (joy, sadness, anger, fear, love, surprise) from a sentence, with a Streamlit web app.

## Model
- Text cleaning: lowercase, remove punctuation, numbers and stopwords
- Compared Naive Bayes (Bag of Words), Naive Bayes (TF-IDF) and Logistic Regression (TF-IDF) using 5-fold cross-validation
- Best model: Logistic Regression + TF-IDF, about 88% test accuracy

## Run it
pip install -r requirements.txt
streamlit run streamlit_app.py

## Files
- `emotion detection ml.ipynb`: data exploration, training and evaluation
- `streamlit_app.py`: web app
- `*.pkl`: saved model, label encoder and model info
- `train.txt`: dataset

## Limitations
The model counts words and ignores word order, so it struggles with sentences that change direction partway through, and it is weak at detecting "love".
