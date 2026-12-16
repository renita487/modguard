"""
ModGuard - basic MVP (end-to-end workflow)
Message -> Rules -> TF-IDF + LR -> (uncertain) Gemini -> Risk -> Action -> Moderator queue + log

Run:  streamlit run app.py
NOTE: the ML model here is trained on a tiny seed set just to show the flow.
      It will be replaced by DravidianCodeMix on Day 2.
"""

import os
import re
import csv
import time
from datetime import datetime
from typing import Literal, Optional

import streamlit as st
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from dotenv import load_dotenv

load_dotenv()

# ---------------- CONFIG ----------------
LOW = 0.35            # below this -> clearly fine (tune on validation data later)
HIGH = 0.70           # above this -> clearly offensive
REPEAT_LIMIT = 3      # flags before risk is raised
LOG_FILE = "log.csv"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


# ---------------- 1. RULES ----------------
THREAT_WORDS = [
    r"\bkill\b", r"\bbeat you\b", r"\bleak\b", r"\bwatch your back\b",
    r"kolluven", r"kolluvom", r"adichiduven", r"adipen", r"vetti",
    r"photo.*leak", r"leak.*photo",
    "கொல்லுவேன்", "அடிப்பேன்",
]
ABUSE_WORDS = [
    r"\bidiot\b", r"\bstupid\b", r"\bloser\b", r"\buseless\b",
    r"\bloosu\b", r"\bmental\b", r"\bpaithiyam\b", r"\bmuttal\b", r"\bwaste fellow\b",
    "முட்டாள்", "லூசு",
]


def check_rules(text):
    t = text.lower()
    for w in THREAT_WORDS:
        if re.search(w, t):
            return "threat"
    for w in ABUSE_WORDS:
        if re.search(w, t):
            return "insult"
    return None


# ---------------- 2. ML (TF-IDF + Logistic Regression) ----------------
SEED_DATA = [
    # (text, 1 = offensive, 0 = fine)
    ("good morning everyone", 0), ("class cancelled today", 0),
    ("anyone has the notes for DSA", 0), ("semma presentation da", 0),
    ("congrats machi", 0), ("enna da late ah vandhutta", 0),
    ("assignment deadline friday", 0), ("lab ku varriya", 0),
    ("nalla irukku bro", 0), ("thanks for sharing", 0),
    ("haha you are so funny", 0), ("vaa saapdalam", 0),
    ("you are an idiot", 1), ("nee oru loosu", 1),
    ("useless fellow get out of the group", 1), ("waste fellow nee", 1),
    ("everyone ignore her she is a loser", 1), ("un moonjiya paaru", 1),
    ("nobody likes you leave", 1), ("stupid girl shut up", 1),
    ("paithiyam maadhiri pesatha", 1), ("dei muttal", 1),
    ("go and die", 1), ("you are so ugly", 1),
]


@st.cache_resource
def train_model():
    texts = [t for t, _ in SEED_DATA]
    labels = [l for _, l in SEED_DATA]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    X = vec.fit_transform(texts)
    model = LogisticRegression(class_weight="balanced", C=10)
    model.fit(X, labels)
    return vec, model


def ml_score(text):
    vec, model = train_model()
    return float(model.predict_proba(vec.transform([text]))[0][1])


# ---------------- 3. GEMINI (only for uncertain cases) ----------------
class ModerationResult(BaseModel):
    is_harmful: bool
    category: Literal["none", "insult", "threat", "targeted_harassment", "other"]
    risk: Literal["low", "medium", "high"]
    confidence: float
    explanation: str
    needs_human_review: bool
    suggested_rewrite: Optional[str] = None


def ask_gemini(text):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        prompt = (
            "You moderate messages in Indian student WhatsApp groups. "
            "Messages may be Tamil, Tanglish or English. Friendly teasing between "
            "friends is NOT harmful. Classify this message. Give a one-sentence "
            "simple explanation. Give a respectful suggested_rewrite only for "
            "insults; never for threats or high risk.\n\nMessage: " + text
        )
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json",
                    "response_schema": ModerationResult},
        )
        return resp.parsed
    except Exception as e:
        st.warning(f"Gemini call failed, using ML result instead: {e}")
        return None


# ---------------- 4. DECISION ENGINE ----------------
def analyse(text, sender):
    start = time.time()
    rule_hit = check_rules(text)
    p = ml_score(text)

    result = {"route": "", "category": "none", "risk": "low",
              "explanation": "", "rewrite": None, "ml_prob": round(p, 2)}

    if rule_hit == "threat":
        result.update(route="rules", category="threat", risk="high",
                      explanation="Contains threatening language.")
    elif p < LOW and not rule_hit:
        result.update(route="ml", category="none", risk="low",
                      explanation="Looks like normal conversation.")
    elif p > HIGH or rule_hit == "insult":
        result.update(route="rules+ml" if rule_hit else "ml",
                      category="insult", risk="medium",
                      explanation="Contains insulting or abusive words.")
    else:
        g = ask_gemini(text)
        if g:
            result.update(route="gemini", category=g.category, risk=g.risk,
                          explanation=g.explanation, rewrite=g.suggested_rewrite)
        else:
            result.update(route="ml (uncertain)", category="other", risk="medium",
                          explanation="Not sure - sent for moderator review.")

    # repetition rule
    counts = st.session_state.flag_counts
    if result["risk"] in ("medium", "high"):
        counts[sender] = counts.get(sender, 0) + 1
        if counts[sender] >= REPEAT_LIMIT and result["risk"] == "medium":
            result["risk"] = "high"
            result["explanation"] += f" (Repeated: {counts[sender]} flags from this sender.)"

    if result["risk"] == "high" or result["category"] == "threat":
        result["rewrite"] = None   # never rewrite threats / high risk

    result["latency_ms"] = int((time.time() - start) * 1000)
    return result


def log(sender, text, r, action):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "sender", "message", "route", "category",
                        "risk", "ml_prob", "latency_ms", "action"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), sender, text,
                    r["route"], r["category"], r["risk"], r["ml_prob"],
                    r["latency_ms"], action])


# ---------------- 5. STREAMLIT UI ----------------
st.set_page_config(page_title="ModGuard", page_icon="🛡️", layout="wide")
for k, v in {"chat": [], "queue": [], "flag_counts": {}, "pending": None}.items():
    st.session_state.setdefault(k, v)

st.title("🛡️ ModGuard")
st.caption("Cyberbullying prevention for Tamil / Tanglish / English student groups - MVP")

chat_tab, mod_tab, log_tab = st.tabs(["💬 Group chat", "🧑‍⚖️ Moderator queue", "📊 Log"])

with chat_tab:
    sender = st.selectbox("You are", ["Arun", "Priya", "Karthik", "Divya"])

    for m in st.session_state.chat:
        st.markdown(f"**{m['sender']}:** {m['text']}")

    text = st.text_input("Type a message", key="msg")
    if st.button("Send") and text.strip():
        r = analyse(text, sender)
        if r["risk"] == "low":
            st.session_state.chat.append({"sender": sender, "text": text})
            log(sender, text, r, "sent")
            st.rerun()
        elif r["risk"] == "medium":
            st.session_state.pending = {"sender": sender, "text": text, "r": r}
        else:
            st.session_state.queue.append({"sender": sender, "text": text, "r": r,
                                           "status": "pending"})
            log(sender, text, r, "held")
            st.error(f"🚫 Message held and moderator alerted.\n\n**Why:** {r['explanation']}")
            st.caption(f"Route: {r['route']} · ML prob {r['ml_prob']} · {r['latency_ms']} ms")

    p = st.session_state.pending
    if p:
        r = p["r"]
        st.warning(f"⚠️ This message may hurt someone.\n\n**Why:** {r['explanation']}")
        if r["rewrite"]:
            st.info(f"💡 Try instead: *{r['rewrite']}*")
        st.caption(f"Route: {r['route']} · ML prob {r['ml_prob']} · {r['latency_ms']} ms")
        c1, c2 = st.columns(2)
        if c1.button("✏️ Edit message"):
            log(p["sender"], p["text"], r, "edited")
            st.session_state.pending = None
            st.rerun()
        if c2.button("Send anyway"):
            st.session_state.chat.append({"sender": p["sender"], "text": p["text"]})
            st.session_state.queue.append({**p, "status": "pending"})
            log(p["sender"], p["text"], r, "sent_after_warning")
            st.session_state.pending = None
            st.rerun()

with mod_tab:
    pending = [q for q in st.session_state.queue if q["status"] == "pending"]
    order = {"high": 0, "medium": 1, "low": 2}
    pending.sort(key=lambda q: order[q["r"]["risk"]])
    if not pending:
        st.success("No incidents to review.")
    for i, q in enumerate(pending):
        r = q["r"]
        icon = "🔴" if r["risk"] == "high" else "🟡"
        with st.container(border=True):
            st.markdown(f"{icon} **{r['risk'].upper()}** · {r['category']} · from **{q['sender']}**")
            st.write(f"> {q['text']}")
            st.caption(f"Why: {r['explanation']} · route: {r['route']}")
            c1, c2 = st.columns(2)
            if c1.button("✅ Confirm", key=f"ok{i}"):
                q["status"] = "confirmed"
                st.rerun()
            if c2.button("❌ Dismiss (false alarm)", key=f"no{i}"):
                q["status"] = "dismissed"
                counts = st.session_state.flag_counts
                counts[q["sender"]] = max(0, counts.get(q["sender"], 0) - 1)
                st.rerun()
    st.caption(f"Flag counts per sender: {st.session_state.flag_counts}")

with log_tab:
    if os.path.exists(LOG_FILE):
        import pandas as pd
        df = pd.read_csv(LOG_FILE)
        st.dataframe(df, width="stretch")
        c1, c2, c3 = st.columns(3)
        c1.metric("Messages checked", len(df))
        c2.metric("Sent to Gemini", f"{(df['route'] == 'gemini').mean() * 100:.0f}%")
        c3.metric("Avg latency", f"{df['latency_ms'].mean():.0f} ms")
    else:
        st.info("No messages yet.")