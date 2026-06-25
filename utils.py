import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Function to predict the next word
def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]    # convert word into number/unique id
    
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]  # Ensure the sequence length matches max_sequence_len-1, Keep only the last words if the input is too long

    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')   # pre padding shorter sequences

    predicted = model.predict(token_list, verbose=0)     # model outputs probabilities for every word in the vocabulary.
    predicted_word_index = np.argmax(predicted, axis=1)  # choose the most probable word, argmax() returns the index of the largest probability

    for word, index in tokenizer.word_index.items():   # convert index back into a word
        if index == predicted_word_index:
            return word
    
    return None   # if no word is found