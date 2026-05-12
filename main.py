import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.utils import to_categoricalecho "# NextWordPrediction" >> README.md
git init
git add README.md
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/nirajkumarkushwaha250-cmd/NextWordPrediction.git
git push -u origin main

# Dataset
sentences = [
    "artificial intelligence is transforming industries",
    "machine learning can improve healthcare",
    "deep learning models require large datasets",
    "python is a powerful programming language",
    "students are learning artificial intelligence",
    "natural language processing helps computers understand text",
    "data science combines statistics and programming",
    "technology is changing the world rapidly",
    "cloud computing provides online storage",
    "cyber security protects digital systems"
]

dataset = sentences * 20

import pandas as pd

df = pd.DataFrame(dataset, columns=["Sentence"])

df.to_csv("dataset.csv", index=False)

print("Dataset saved successfully!")

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(dataset)

total_words = len(tokenizer.word_index) + 1

# Create sequences
input_sequences = []

for line in dataset:
    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i + 1]
        input_sequences.append(n_gram_sequence)

# Padding
max_sequence_len = max([len(x) for x in input_sequences])

input_sequences = np.array(
    pad_sequences(input_sequences,
                  maxlen=max_sequence_len,
                  padding='pre')
)

X = input_sequences[:, :-1]
y = input_sequences[:, -1]

y = to_categorical(y, num_classes=total_words)

print("Vocabulary Size:", total_words)

print("Maximum Sequence Length:", max_sequence_len)

print("Sample Sequences:")
print(input_sequences[:5])

# Model
model = Sequential()

model.add(Embedding(total_words, 64,
                    input_length=max_sequence_len - 1))

model.add(LSTM(100))

model.add(Dense(total_words, activation='softmax'))

model.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

# Train
history = model.fit(X, y, epochs=50, verbose=1)

# Prediction Function
def predict_next_word(text):

    token_list = tokenizer.texts_to_sequences([text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding='pre'
    )

    predicted = np.argmax(
        model.predict(token_list, verbose=0),
        axis=-1
    )

    for word, index in tokenizer.word_index.items():
        if index == predicted:
            return word

# Test
text = "artificial intelligence is"

print("Input:", text)

print("Predicted Word:", predict_next_word(text))

# Accuracy Graph
plt.plot(history.history['accuracy'])
plt.title("Accuracy Graph")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.show()

# Loss Graph
plt.plot(history.history['loss'])
plt.title("Loss Graph")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()