import streamlit as st
import pickle
from tensorflow.keras.models import load_model
from utils import predict_next_word

# Page Configuration
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="📝",
    layout="centered"
)

# Load Model
model = load_model("next_word_lstm.keras")

# Load Tokenizer
with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

# Title
st.title("📝 Next Word Predictor")
st.write(
    "Predict the next word in a sentence using a trained LSTM model."
)

st.divider()

# Input
input_text = st.text_input(
    "Enter a sequence of words",
    value="To be or not to"
)

# Prediction
if st.button("Predict Next Word", use_container_width=True):

    if input_text.strip():

        max_sequence_len = model.input_shape[1] + 1

        next_word = predict_next_word(
            model,
            tokenizer,
            input_text,
            max_sequence_len
        )

        st.success(f"**Predicted Next Word:** {next_word}")

    else:
        st.warning("Please enter a sequence of words.")

st.divider()
st.caption("Built with TensorFlow, Keras and Streamlit")