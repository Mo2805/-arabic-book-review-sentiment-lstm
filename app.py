"""Streamlit app: Arabic book-review sentiment (LSTM trained on LABR).

Run:  streamlit run app.py
Needs sentiment_model.pt and vocab.json in the same folder
(downloaded from the Colab notebook after training).
"""
import json
import os
import re

import streamlit as st
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "sentiment_model.pt")
VOCAB_PATH = os.path.join(HERE, "vocab.json")

# --- Same Arabic preprocessing as the v2/v3 training notebooks ---
URL_RE = re.compile(r"https?://\S+|www\.\S+|\S+@\S+")
DIACRITICS_RE = re.compile(r"[\u064b-\u0652\u0670\u0640]")
REPEAT_RE = re.compile(r"(.)\1{2,}")
NEG = {"لا","لم","لن","ما","مش","مو","ليس","ليست","غير","بدون","عدم","مفيش","مافيش","ولا","لست"}


def clean_text(text):
    text = URL_RE.sub(" ", str(text)); text = DIACRITICS_RE.sub("", text)
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"[:;]-?\)+", " <POS_EMO> ", text); text = re.sub(r"[:;]-?\(+", " <NEG_EMO> ", text)
    text = text.replace("؟", " ? ").replace("!", " ! ").replace("،", " , ").replace(".", " . ").replace("؛", " ; ")
    text = re.sub(r"[^\u0621-\u064a\s!?.,;< >_A-Z]", " ", text)
    out = []
    for w in text.split():
        if REPEAT_RE.search(w): w = REPEAT_RE.sub(r"\1\1", w) + " <ELONG>"
        out.append(w)
    res, scope = [], 0
    for w in " ".join(out).split():
        if w in {".", ",", ";", "!", "?"}: scope = 0; res.append(w); continue
        if w in NEG: scope = 3; res.append(w); continue
        if scope > 0 and not w.startswith("<"): res.append("NEG_" + w); scope -= 1
        else: res.append(w)
    return " ".join(res).strip()


class SentimentLSTM(nn.Module):
    """Bidirectional LSTM with mean+max pooling (v2/v3; hidden size read from checkpoint)."""
    def __init__(self, vocab_size, embed_dim=300, hidden_dim=128, dropout=0.45):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 4, 1)

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        mask = (torch.arange(out.size(1))[None, :] < lengths[:, None]).unsqueeze(-1)
        mean = (out * mask).sum(1) / lengths.clamp(min=1).unsqueeze(-1)
        mx = out.masked_fill(~mask, -1e9).max(1).values
        return self.fc(self.dropout(torch.cat([mean, mx], 1))).squeeze(1)


@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    with open(VOCAB_PATH, encoding="utf-8") as f:
        saved = json.load(f)
    model = SentimentLSTM(checkpoint["vocab_size"], checkpoint["embed_dim"],
                          checkpoint["hidden_dim"], checkpoint["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, saved["vocab"], saved["max_len"], checkpoint.get("threshold", 0.5)


def predict(model, vocab, max_len, text):
    ids = [vocab.get(w, 1) for w in clean_text(text).split()]
    if len(ids) > max_len: ids = ids[:max_len//2] + ids[-(max_len - max_len//2):]
    ids = ids or [1]
    with torch.no_grad():
        logit = model(torch.tensor([ids]), torch.tensor([len(ids)]))
    return torch.sigmoid(logit).item()  # P(positive)


st.set_page_config(page_title="Arabic Book Review Sentiment Analysis",
                   page_icon="📚", layout="centered")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #155e63 100%);}
.block-container {max-width: 820px; padding-top: 2.2rem;}
.hero {background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.18);
  border-radius: 20px; padding: 28px 30px; margin-bottom: 22px; color: #fff;
  box-shadow: 0 18px 40px rgba(0,0,0,.35);}
.hero h1 {font-size: 2.1rem; margin: 0 0 8px 0; color: #fff;}
.hero p {color: #dbeafe; font-size: 1.05rem; margin: 0;}
.badge {display:inline-block; background:#f59e0b; color:#111827; font-weight:700;
  border-radius:999px; padding:4px 14px; font-size:.85rem; margin-bottom:14px;}
.card {background:#ffffff; border-radius:18px; padding:24px 26px;
  box-shadow: 0 14px 34px rgba(0,0,0,.30); margin-bottom:18px;}
.result-pos {background:linear-gradient(90deg,#16a34a,#22c55e); color:#fff;
  border-radius:16px; padding:20px 24px; font-size:1.35rem; font-weight:700;}
.result-neg {background:linear-gradient(90deg,#dc2626,#f97316); color:#fff;
  border-radius:16px; padding:20px 24px; font-size:1.35rem; font-weight:700;}
textarea {direction: rtl; text-align: right; font-size: 1.15rem !important;
  border-radius: 12px !important;}
.stButton > button {background: linear-gradient(90deg,#2563eb,#06b6d4); color:#fff;
  border:0; border-radius:12px; padding:.65rem 2.2rem; font-size:1.05rem; font-weight:700;}
.footer {color:#cbd5e1; text-align:center; font-size:.9rem; margin-top:10px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <span class="badge">NLP Project 1 &middot; BiLSTM &middot; LABR Dataset</span>
  <h1>📚 Arabic Book Review Sentiment Analysis</h1>
  <p>Type an Arabic book review and the model will tell you whether the
     opinion is positive or negative, with a confidence score.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📊 Model Performance")
    st.metric("Test F1-Score", "83.78%")
    st.metric("Test Accuracy", "83.09%")
    st.metric("Precision", "80.51%")
    st.metric("Recall", "87.33%")
    st.divider()
    st.write("**Model:** Bidirectional LSTM (hidden 192)")
    st.write("**Embeddings:** Pretrained Arabic-news (300d)")
    st.write("**Dataset:** LABR — 47,729 binary reviews")
    st.write("**Training:** 33,410 reviews, early stopping, "
             "threshold chosen on validation only")

if not (os.path.exists(MODEL_PATH) and os.path.exists(VOCAB_PATH)):
    st.error("Model files not found. Please place `sentiment_model.pt` and "
             "`vocab.json` in the same folder as `app.py`. "
             "Both files are downloaded from the Colab notebook after training.")
    st.stop()

model, vocab, max_len, threshold = load_model()

EXAMPLES = {
    "😊 Positive example": "الكتاب رائع جدا واستمتعت بكل صفحة فيه وأنصح بقراءته",
    "😞 Negative example": "رواية مملة جدا ولم أستطع إكمالها، أسلوبها ضعيف ولا أنصح بها",
    "😐 Neutral example": "الكتاب بيتكلم عن تاريخ مصر الحديث وعدد صفحاته 300 صفحة",
}
if "review_text" not in st.session_state:
    st.session_state.review_text = ""

cols = st.columns(3)
for col, (label, text) in zip(cols, EXAMPLES.items()):
    if col.button(label, use_container_width=True):
        st.session_state.review_text = text

review = st.text_area("✍️ Write your Arabic review:", height=150,
                      key="review_text",
                      placeholder="مثال: الكتاب رائع واستمتعت بكل صفحة فيه")

if st.button("🔍 Analyze Sentiment", type="primary"):
    if not clean_text(review):
        st.warning("Please write an Arabic review first.")
    else:
        prob = predict(model, vocab, max_len, review)
        if prob >= threshold:
            st.markdown(f'<div class="result-pos">😊 Positive &mdash; '
                        f'Confidence {prob:.1%}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-neg">😞 Negative &mdash; '
                        f'Confidence {1 - prob:.1%}</div>', unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns(2)
        c1.metric("Positive probability", f"{prob:.1%}")
        c2.metric("Negative probability", f"{1 - prob:.1%}")
        st.progress(prob)
        st.caption("Note: the model has two classes only (positive / negative). "
                   "Neutral reviews are classified into one of them, usually "
                   "with low confidence.")

st.markdown('<div class="footer">Arabic Sentiment Analysis &middot; '
            'Bidirectional LSTM trained on LABR</div>', unsafe_allow_html=True)
