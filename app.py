"""SmartSummarize - Seq2Seq (LSTM encoder-decoder) text summarization web app.

Uses the trained Keras models in ./model if present; otherwise falls back to a
lightweight extractive summarizer so the site never crashes.
"""
import os, re, pickle, math
from collections import Counter
from flask import Flask, render_template, request, jsonify

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")
MIN_WORDS, MAX_CHARS = 30, 20000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024

STOP = set("""a an the and or but if then of to in on at by for with from as is are was were be been it its this
that these those he she they we you i his her their our your not no so than too very can will would should could
has have had do does did into about over also which who whom what when where while there here more most such""".split())


# ---------------------------------------------------------------- model loading
class Seq2SeqSummarizer:
    """Greedy-decoding inference with separate encoder / decoder models."""

    def __init__(self):
        self.ready, self.reason = False, ""
        try:
            files = ["encoder_model.h5", "decoder_model.h5", "tokenizer.pkl"]
            if not all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in files):
                self.reason = "Trained model files not found in /model"
                return
            from tensorflow.keras.models import load_model
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            self.pad = pad_sequences
            self.encoder = load_model(os.path.join(MODEL_DIR, "encoder_model.h5"), compile=False)
            self.decoder = load_model(os.path.join(MODEL_DIR, "decoder_model.h5"), compile=False)
            with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
                t = pickle.load(f)
            self.w2i, self.i2w = t["word_index"], t["index_word"]
            self.max_text, self.max_sum = t["max_text_len"], t["max_sum_len"]
            self.ready = True
        except Exception as e:  # never crash on a bad / missing model
            self.reason = f"Model could not be loaded: {e}"

    def summarize(self, text):
        import numpy as np
        seq = [self.w2i.get(w, self.w2i.get("<unk>", 1)) for w in tokenize(text)]
        seq = self.pad([seq], maxlen=self.max_text, padding="post", truncating="post")
        h, c = self.encoder.predict(seq, verbose=0)           # context vector
        tok, out = self.w2i["<start>"], []
        for _ in range(self.max_sum):
            probs, h, c = self.decoder.predict([np.array([[tok]]), h, c], verbose=0)
            tok = int(np.argmax(probs[0, -1, :]))              # softmax -> argmax
            word = self.i2w.get(tok, "")
            if word == "<end>" or not word:
                break
            out.append(word)
        return " ".join(out).strip()


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


# ---------------------------------------------------------------- fallback
def extractive_summary(text):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sents) <= 2:
        return " ".join(sents)
    freq = Counter(w for w in tokenize(text) if w not in STOP and len(w) > 2)
    top = max(freq.values()) if freq else 1
    scores = []
    for i, s in enumerate(sents):
        words = [w for w in tokenize(s) if w not in STOP]
        score = sum(freq[w] / top for w in words) / (math.sqrt(len(words)) + 1)
        score *= 1.2 if i == 0 else 1.0                          # lead bias
        scores.append((score, i))
    k = min(5, max(2, round(len(sents) * 0.3)))
    keep = sorted(i for _, i in sorted(scores, reverse=True)[:k])
    return " ".join(sents[i] for i in keep)


model = Seq2SeqSummarizer()
print("[SmartSummarize]", "Seq2Seq model loaded." if model.ready else f"Fallback mode. {model.reason}")


def summarize_text(text):
    if model.ready:
        try:
            s = model.summarize(text)
            if len(s.split()) >= 3:
                return s, "seq2seq-lstm"
        except Exception as e:
            print("[SmartSummarize] inference error:", e)
    return extractive_summary(text), "fallback-extractive"


# ---------------------------------------------------------------- routes
for route, tpl in [("/", "index"), ("/summarizer", "summarizer"), ("/how-it-works", "how-it-works"),
                   ("/model", "model"), ("/about", "about")]:
    app.add_url_rule(route, tpl, (lambda t: lambda: render_template(f"{t}.html", page=t))(tpl))


@app.post("/summarize")
def summarize():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        return jsonify(error="Invalid request. Send JSON like {\"text\": \"...\"}."), 400
    text = re.sub(r"\s+", " ", data["text"]).strip()
    if not text:
        return jsonify(error="Please enter some text to summarize."), 400
    n = len(text.split())
    if n < MIN_WORDS:
        return jsonify(error=f"Text is too short ({n} words). Enter at least {MIN_WORDS} words."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"Text is too long. Limit is {MAX_CHARS:,} characters."), 413
    try:
        summary, engine = summarize_text(text)
    except Exception as e:
        app.logger.exception(e)
        return jsonify(error="Something went wrong while summarizing. Please try again."), 500
    return jsonify(summary=summary, engine=engine)


@app.get("/status")
def status():
    return jsonify(model_loaded=model.ready, note=model.reason or "Seq2Seq model active")


@app.errorhandler(404)
def nf(e):
    if request.path.startswith("/summarize"):
        return jsonify(error="Not found"), 404
    return render_template("index.html", page="index"), 404


@app.errorhandler(413)
def too_big(e):
    return jsonify(error="Request too large."), 413


@app.errorhandler(500)
def err(e):
    return jsonify(error="Internal server error."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
