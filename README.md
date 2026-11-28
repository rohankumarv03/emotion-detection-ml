# Emotion Detection Using Machine Learning

A machine learning project that predicts emotions from text using Natural Language Processing (NLP).

## Emotions Detected
- Joy
- Sadness
- Anger
- Fear
- Love
- Surprise

## Models Used
1. Naive Bayes (Bag of Words)
2. Naive Bayes (TF-IDF)
3. Logistic Regression (TF-IDF)

**Best Model:** Logistic Regression with TF-IDF

**Test Accuracy:** Approximately 88%

## Technologies
Python, Pandas, NumPy, Scikit-learn, NLTK, Streamlit.

## Features
- Text preprocessing
- Emotion classification
- Model comparison using 5-fold cross-validation
- Interactive Streamlit web application

## Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run streamlit_app.py
```

## Project Files
- `emotion detection ml.ipynb` – Model training and evaluation
- `streamlit_app.py` – Streamlit application
- `train.txt` – Dataset
- `*.pkl` – Saved model files

## Limitations
The model has limited contextual understanding because it relies on word-based TF-IDF features. It may struggle with sarcasm, changing sentence meaning, and identifying love.

## Future Improvements
- Implement advanced NLP models.
- Improve emotion classification accuracy.
- Enhance contextual understanding.

<img width="1893" height="920" alt="image" src="https://github.com/user-attachments/assets/c5f5403e-d8a4-4593-8435-37668c372b5c" />
<img width="1910" height="908" alt="Screenshot 2026-11-29 013501" src="https://github.com/user-attachments/assets/f12d3d06-d0e9-4e5c-9d8a-e9563d46cd76" />

