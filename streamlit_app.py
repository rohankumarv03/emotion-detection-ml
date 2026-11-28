import pickle
import string

import streamlit as st

st.set_page_config(page_title="Emotion Classifier", layout="wide")


@st.cache_resource
def load_artifacts():
    with open("emotion_pipeline.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    return model, encoder


model, label_encoder = load_artifacts()


# Same cleaning that was used during training:
# lowercase -> remove punctuation -> remove digits -> remove non-ASCII.
def clean_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = "".join(ch for ch in text if not ch.isdigit())
    text = "".join(ch for ch in text if ch.isascii())
    return text


def predict_sorted(text: str):
    """Return [(emotion, probability), ...] sorted from highest to lowest."""
    probs = model.predict_proba([clean_text(text)])[0]
    labels = label_encoder.inverse_transform(model.classes_)
    return sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)


# One screen, no scrolling
st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        overflow: hidden !important;
        height: 100vh;
    }
    header[data-testid="stHeader"], footer, #MainMenu {display: none !important;}
    .block-container {padding: 1.5rem 2rem 0 2rem !important; max-width: 100% !important;}
    textarea {font-size: 1.05rem !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns(2, gap="large")

with left:
    st.title("Emotion Classifier")
    st.write("Enter a sentence to predict its emotion.")
    user_text = st.text_area(
        "Your text",
        height=220,
        placeholder="I am really excited about today!",
    )
    predict = st.button("Predict Emotion", type="primary", width="stretch")

with right:
    if predict:
        if user_text.strip():
            results = predict_sorted(user_text)
            top_emotion, top_prob = results[0]

            st.subheader("Predicted emotion")
            st.success(f"{top_emotion.title()} ({top_prob:.2%})")

            st.subheader("Prediction probabilities")
            for emotion, prob in results:
                st.write(f"{emotion.title()}: {prob:.2%}")
                st.progress(float(prob))
        else:
            st.warning("Please enter some text.")
