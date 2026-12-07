"""Train the Seq2Seq (LSTM) summarizer.  Usage: python train_model.py
Expects dataset/data.csv with columns: text,summary
Outputs model/encoder_model.h5, model/decoder_model.h5, model/tokenizer.pkl
"""
import re, pickle, numpy as np, pandas as pd
from collections import Counter
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_TEXT, MAX_SUM, VOCAB, EMB, UNITS, EPOCHS = 200, 30, 15000, 128, 256, 10

tok = lambda s: re.findall(r"[a-z0-9']+", str(s).lower())
df = pd.read_csv("dataset/data.csv").dropna()
texts = [tok(t) for t in df["text"]]
sums = [["<start>"] + tok(s) + ["<end>"] for s in df["summary"]]

cnt = Counter(w for d in texts + sums for w in d)
vocab = ["<pad>", "<unk>", "<start>", "<end>"] + [w for w, _ in cnt.most_common(VOCAB - 4) if w not in ("<start>", "<end>")]
w2i = {w: i for i, w in enumerate(vocab)}
i2w = {i: w for w, i in w2i.items()}
enc = lambda docs, n: pad_sequences([[w2i.get(w, 1) for w in d] for d in docs], maxlen=n, padding="post", truncating="post")

X, Y = enc(texts, MAX_TEXT), enc(sums, MAX_SUM)
dec_in, dec_out = Y[:, :-1], Y[:, 1:, None]
V = len(vocab)

# Encoder: Embedding -> LSTM -> context vector [h, c]
e_in = Input((MAX_TEXT,))
e_emb = Embedding(V, EMB, mask_zero=True)(e_in)
_, h, c = LSTM(UNITS, return_state=True)(e_emb)
# Decoder: Embedding -> LSTM(initial_state=context) -> Dense(softmax)
d_in = Input((None,))
d_emb_layer = Embedding(V, EMB, mask_zero=True)
d_lstm = LSTM(UNITS, return_sequences=True, return_state=True)
d_dense = Dense(V, activation="softmax")
d_seq, _, _ = d_lstm(d_emb_layer(d_in), initial_state=[h, c])
model = Model([e_in, d_in], d_dense(d_seq))
model.compile("adam", "sparse_categorical_crossentropy")
model.fit([X, dec_in], dec_out, batch_size=64, epochs=EPOCHS, validation_split=0.1)

# Inference models
encoder = Model(e_in, [h, c])
sh, sc, si = Input((UNITS,)), Input((UNITS,)), Input((None,))
o, nh, nc = d_lstm(d_emb_layer(si), initial_state=[sh, sc])
decoder = Model([si, sh, sc], [d_dense(o), nh, nc])

encoder.save("model/encoder_model.h5")
decoder.save("model/decoder_model.h5")
with open("model/tokenizer.pkl", "wb") as f:
    pickle.dump(dict(word_index=w2i, index_word=i2w, max_text_len=MAX_TEXT, max_sum_len=MAX_SUM), f)
print("Saved encoder, decoder and tokenizer to ./model")
