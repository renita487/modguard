# ModGuard

AI-powered cyberbullying prevention for Tamil / Tanglish / English student communities.

Rules → TF-IDF + Logistic Regression → Gemini (uncertain cases only) → risk-based action → human moderator.

See [SPEC.md](SPEC.md) for the full spec and [DEBT.md](DEBT.md) for open questions and bets.

## Setup (once the app is built)

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your Gemini key
streamlit run app/streamlit_app.py
```
