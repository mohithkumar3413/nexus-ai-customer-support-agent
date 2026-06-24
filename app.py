import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk
import html

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="NexusAI — Customer Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# NLTK
# =========================================================
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

# =========================================================
# SESSION STATE
# =========================================================
if "chat" not in st.session_state:
    st.session_state.chat = []
if "bleu_score" not in st.session_state:
    st.session_state.bleu_score = None
if "last_confidence" not in st.session_state:
    st.session_state.last_confidence = None

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif !important;
}

.stApp {
    background: #04070f;
    color: #e8edf5;
    min-height: 100vh;
}

#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* TOPBAR */
.topbar {
    position: sticky;
    top: 0;
    z-index: 100;
    background: rgba(4,7,15,0.85);
    backdrop-filter: blur(20px);
    border-bottom: 1px solid rgba(99,179,237,0.12);
    padding: 0 40px;
    height: 64px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.topbar-logo {
    display: flex;
    align-items: center;
    gap: 10px;
}
.logo-icon {
    width: 34px; height: 34px;
    background: linear-gradient(135deg, #00d4ff, #7c3aed);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; font-weight: 900; color: white;
}
.logo-text {
    font-size: 18px; font-weight: 700;
    background: linear-gradient(90deg, #00d4ff, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.3px;
}
.topbar-badges {
    display: flex; gap: 8px; align-items: center;
}
.topbar-badge {
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.badge-live {
    background: rgba(0,212,127,0.15);
    border: 1px solid rgba(0,212,127,0.3);
    color: #00d47f;
}
.badge-rag {
    background: rgba(0,212,255,0.10);
    border: 1px solid rgba(0,212,255,0.2);
    color: #00d4ff;
}
.badge-nlp {
    background: rgba(167,139,250,0.10);
    border: 1px solid rgba(167,139,250,0.2);
    color: #a78bfa;
}

/* PAGE WRAPPER */
.page-wrap {
    padding: 32px 40px 60px 40px;
    max-width: 1400px;
    margin: 0 auto;
}

/* HERO */
.hero-section {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 40px;
    align-items: center;
    padding: 48px 0 40px 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    margin-bottom: 36px;
}
.hero-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #00d4ff;
    margin-bottom: 14px;
}
.hero-title {
    font-size: 3rem;
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -1.5px;
    color: #ffffff;
    margin-bottom: 16px;
}
.hero-title span {
    background: linear-gradient(90deg, #00d4ff, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-desc {
    font-size: 15px;
    line-height: 1.7;
    color: #8896a7;
    max-width: 420px;
    margin-bottom: 28px;
}
.hero-stats {
    display: flex;
    gap: 28px;
}
.hero-stat-val {
    font-size: 26px;
    font-weight: 700;
    color: white;
    font-family: 'JetBrains Mono', monospace;
}
.hero-stat-label {
    font-size: 11px;
    color: #5a6880;
    font-weight: 500;
    margin-top: 2px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* METRIC STRIP */
.metric-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 32px;
}
.metric-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 16px 16px 0 0;
}
.metric-card.cyan::before  { background: linear-gradient(90deg, #00d4ff, transparent); }
.metric-card.purple::before { background: linear-gradient(90deg, #a78bfa, transparent); }
.metric-card.green::before  { background: linear-gradient(90deg, #00d47f, transparent); }
.metric-card.pink::before   { background: linear-gradient(90deg, #f472b6, transparent); }
.metric-card:hover { border-color: rgba(255,255,255,0.14); }
.metric-icon {
    font-size: 20px;
    margin-bottom: 12px;
}
.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: white;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -1px;
    margin-bottom: 4px;
}
.metric-label {
    font-size: 12px;
    color: #5a6880;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.metric-sub {
    font-size: 11px;
    color: #3a4a60;
    margin-top: 6px;
}

/* MAIN GRID */
.main-grid {
    display: grid;
    grid-template-columns: 1fr 340px;
    gap: 24px;
    align-items: start;
}

/* CHAT PANEL */
.chat-panel {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 24px;
    overflow: hidden;
}
.chat-panel-header {
    padding: 20px 24px;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(255,255,255,0.02);
}
.chat-panel-title {
    font-size: 15px;
    font-weight: 600;
    color: #e8edf5;
    display: flex;
    align-items: center;
    gap: 8px;
}
.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #00d47f;
    box-shadow: 0 0 8px #00d47f;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}
.chat-panel-body {
    padding: 20px;
}

/* CHAT WINDOW BOX INSIDE PANEL */
.chat-window-wrap {
    margin-top: 18px;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 18px;
    background: rgba(255,255,255,0.02);
    overflow: hidden;
}

/* RIGHT SIDEBAR */
.sidebar-stack {
    display: flex;
    flex-direction: column;
    gap: 16px;
}
.side-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 20px;
}
.side-card-title {
    font-size: 13px;
    font-weight: 700;
    color: #e8edf5;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* CONFIDENCE BAR */
.conf-bar-wrap {
    background: rgba(255,255,255,0.05);
    border-radius: 8px;
    height: 8px;
    overflow: hidden;
    margin-top: 8px;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, #00d4ff, #a78bfa);
    transition: width 0.5s ease;
}
.conf-value {
    font-size: 32px;
    font-weight: 700;
    color: white;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -1px;
}
.conf-label {
    font-size: 11px;
    color: #5a6880;
    margin-top: 2px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* TECH TAGS */
.tech-tag {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 10px;
    border-radius: 8px;
    font-size: 11px;
    font-weight: 600;
    margin: 3px;
    font-family: 'JetBrains Mono', monospace;
}
.tag-cyan   { background: rgba(0,212,255,0.08);  border: 1px solid rgba(0,212,255,0.2);  color: #00d4ff; }
.tag-purple { background: rgba(167,139,250,0.08); border: 1px solid rgba(167,139,250,0.2); color: #a78bfa; }
.tag-green  { background: rgba(0,212,127,0.08);  border: 1px solid rgba(0,212,127,0.2);  color: #00d47f; }
.tag-pink   { background: rgba(244,114,182,0.08); border: 1px solid rgba(244,114,182,0.2); color: #f472b6; }

/* INPUT */
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    color: #e8edf5 !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 14px !important;
    padding: 14px 18px !important;
    font-size: 14px !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.stTextInput > div > div > input:focus {
    border-color: rgba(0,212,255,0.4) !important;
    box-shadow: 0 0 0 3px rgba(0,212,255,0.08) !important;
}
.stTextInput label {
    color: #5a6880 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}

/* BUTTONS */
.stButton > button {
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 20px !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    color: white !important;
    background: linear-gradient(135deg, #0099cc, #6d28d9) !important;
    box-shadow: 0 4px 20px rgba(0,153,204,0.25) !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.3px !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(0,153,204,0.35) !important;
    filter: brightness(1.1) !important;
}
.stDownloadButton > button {
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 20px !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    color: white !important;
    background: linear-gradient(135deg, #059669, #0d9488) !important;
    box-shadow: 0 4px 20px rgba(5,150,105,0.25) !important;
    width: 100% !important;
}

/* METRICS */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 14px !important;
    padding: 16px !important;
}
div[data-testid="metric-container"] label {
    color: #5a6880 !important;
    font-size: 11px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}
div[data-testid="metric-container"] [data-testid="metric-value"] {
    color: white !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #00d4ff, #a78bfa) !important;
}
.stInfo, .stSuccess {
    border-radius: 12px !important;
    border: none !important;
    font-size: 13px !important;
}
div[data-testid="stExpander"] {
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 14px !important;
    background: rgba(255,255,255,0.02) !important;
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 2px; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# =========================================================
# KNOWLEDGE BASE
# =========================================================
knowledge_base = [
    "Refunds are processed within 3-5 business days after approval.",
    "Password reset is available via the forgot password link on the login page.",
    "Payments are confirmed within 24 hours and you will receive an email receipt.",
    "Technical issues are escalated to our senior support team within 1 hour.",
    "Subscription plan changes apply at the start of your next billing cycle.",
    "Login issues can usually be fixed by clearing your browser cache or resetting credentials.",
    "Account issues including billing disputes are resolved within 1-2 business days.",
    "Shipping typically takes 5-7 business days for standard delivery.",
    "You can track your order via the link sent to your registered email.",
    "Our support team is available 24/7 via chat, email, and phone."
]

kb_embeddings = model.encode(knowledge_base)

reference_answers = {
    "refund": "Refunds are processed within 3-5 business days after approval.",
    "password": "Password reset is available via the forgot password link on the login page.",
    "payment": "Payments are confirmed within 24 hours and you will receive an email receipt.",
    "technical": "Technical issues are escalated to our senior support team within 1 hour.",
    "subscription": "Subscription plan changes apply at the start of your next billing cycle.",
    "login": "Login issues can usually be fixed by clearing your browser cache or resetting credentials.",
    "account": "Account issues including billing disputes are resolved within 1-2 business days.",
    "shipping": "Shipping typically takes 5-7 business days for standard delivery.",
    "track": "You can track your order via the link sent to your registered email.",
    "support": "Our support team is available 24/7 via chat, email, and phone."
}

# =========================================================
# FUNCTIONS
# =========================================================
def get_timestamp():
    return datetime.now().strftime("%I:%M %p")

def retrieve_context(message):
    query_embedding = model.encode([message])
    scores = cosine_similarity(query_embedding, kb_embeddings)
    best_index = int(np.argmax(scores))
    best_score = float(scores[0][best_index])

    if best_score < 0.30:
        return (
            "I couldn't find a precise answer for that. Please contact our support team directly at support@nexusai.com or call 1-800-NEXUS.",
            best_score
        )
    return knowledge_base[best_index], best_score

def generate_report():
    data = [{"Role": m["role"], "Message": m["text"], "Time": m["time"]} for m in st.session_state.chat]
    return pd.DataFrame(data).to_csv(index=False)

def calculate_bleu():
    scores = []
    smoother = SmoothingFunction().method1

    for i in range(0, len(st.session_state.chat), 2):
        if i + 1 < len(st.session_state.chat):
            user_msg = st.session_state.chat[i]["text"].lower()
            ai_msg = st.session_state.chat[i + 1]["text"].lower()

            reference = next((ref for key, ref in reference_answers.items() if key in user_msg), None)
            if reference:
                score = sentence_bleu(
                    [word_tokenize(reference.lower())],
                    word_tokenize(ai_msg),
                    smoothing_function=smoother
                )
                scores.append(score)

    return round(sum(scores) / len(scores), 4) if scores else 0.0

def build_chat_html(chat_messages):
    if not chat_messages:
        suggestions = [
            "How long does a refund take?",
            "How do I reset my password?",
            "When are payments confirmed?",
            "I have a technical issue",
            "How do I track my order?"
        ]
        pills = "".join([
            f'<div style="display:inline-block;padding:8px 14px;border-radius:20px;'
            f'background:rgba(0,212,255,0.07);border:1px solid rgba(0,212,255,0.15);'
            f'color:#00d4ff;font-size:12px;margin:4px;cursor:default;'
            f'font-family:Space Grotesk,sans-serif;">{html.escape(s)}</div>'
            for s in suggestions
        ])

        bubbles = f"""
        <div style="padding:28px 0;">
          <div style="text-align:center;margin-bottom:24px;">
            <div style="font-size:42px;margin-bottom:10px;">⚡</div>
            <div style="font-size:15px;font-weight:600;color:#e8edf5;
                        font-family:Space Grotesk,sans-serif;margin-bottom:6px;">
              NexusAI Support is ready
            </div>
            <div style="font-size:12px;color:#5a6880;font-family:Space Grotesk,sans-serif;">
              Ask anything about your account, orders, payments, shipping, or technical issues
            </div>
          </div>
          <div style="text-align:center;">{pills}</div>
        </div>
        """
    else:
        bubbles = ""
        for msg in chat_messages:
            safe_text = html.escape(msg["text"]).replace("\n", "<br>")
            safe_time = html.escape(msg["time"])

            if msg["role"] == "You":
                bubbles += f"""
                <div style="display:flex;justify-content:flex-end;margin:12px 0;">
                  <div style="max-width:72%;">
                    <div style="background:linear-gradient(135deg,#0369a1,#4f46e5);
                                color:white;padding:13px 17px;
                                border-radius:18px 18px 4px 18px;
                                font-size:13px;line-height:1.6;
                                font-family:Space Grotesk,sans-serif;
                                box-shadow:0 4px 20px rgba(79,70,229,0.3);">
                      {safe_text}
                    </div>
                    <div style="font-size:10px;color:#3a4a60;text-align:right;
                                margin-top:4px;font-family:Space Grotesk,sans-serif;">
                      You • {safe_time}
                    </div>
                  </div>
                </div>
                """
            else:
                bubbles += f"""
                <div style="display:flex;justify-content:flex-start;margin:12px 0;gap:10px;">
                  <div style="width:30px;height:30px;border-radius:10px;flex-shrink:0;
                              background:linear-gradient(135deg,#00d4ff22,#a78bfa22);
                              border:1px solid rgba(0,212,255,0.2);
                              display:flex;align-items:center;justify-content:center;
                              font-size:14px;margin-top:2px;">⚡</div>
                  <div style="max-width:72%;">
                    <div style="background:rgba(255,255,255,0.05);
                                color:#e8edf5;padding:13px 17px;
                                border-radius:18px 18px 18px 4px;
                                border:1px solid rgba(255,255,255,0.08);
                                font-size:13px;line-height:1.6;
                                font-family:Space Grotesk,sans-serif;
                                box-shadow:0 4px 16px rgba(0,0,0,0.3);">
                      {safe_text}
                    </div>
                    <div style="font-size:10px;color:#3a4a60;
                                margin-top:4px;font-family:Space Grotesk,sans-serif;">
                      NexusAI • {safe_time}
                    </div>
                  </div>
                </div>
                """

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0a0f1d;
    font-family: 'Space Grotesk', sans-serif;
    padding: 14px 14px 8px 14px;
    color: #e8edf5;
  }}
  .chat-shell {{
    min-height: 420px;
    max-height: 620px;
    overflow-y: auto;
    padding-right: 6px;
  }}
  ::-webkit-scrollbar {{ width: 5px; }}
  ::-webkit-scrollbar-track {{ background: transparent; }}
  ::-webkit-scrollbar-thumb {{ background: rgba(255,255,255,0.12); border-radius: 10px; }}
</style>
</head>
<body>
  <div class="chat-shell">
    {bubbles}
    <div id="chat-end"></div>
  </div>
  <script>
    const end = document.getElementById("chat-end");
    if (end) {{
      end.scrollIntoView({{ behavior: "smooth", block: "end" }});
    }}
  </script>
</body>
</html>
"""

# =========================================================
# TOPBAR
# =========================================================
st.markdown("""
<div class="topbar">
  <div class="topbar-logo">
    <div class="logo-icon">N</div>
    <div class="logo-text">NexusAI</div>
  </div>
  <div class="topbar-badges">
    <span class="topbar-badge badge-live">● Live</span>
    <span class="topbar-badge badge-rag">RAG Powered</span>
    <span class="topbar-badge badge-nlp">Semantic NLP</span>
  </div>
</div>
<div class="page-wrap">
""", unsafe_allow_html=True)

# =========================================================
# HERO
# =========================================================
total_conversations = len(st.session_state.chat) // 2
confidence_pct = round(st.session_state.last_confidence * 100, 1) if st.session_state.last_confidence else 0

st.markdown(f"""
<div class="hero-section">
  <div>
    <div class="hero-eyebrow">⚡ AI-Powered Customer Intelligence</div>
    <div class="hero-title">Support that<br><span>thinks faster</span><br>than tickets pile up</div>
    <div class="hero-desc">
      Semantic RAG retrieval meets real-time NLP evaluation.
      Built for scale, designed for accuracy, measured with BLEU.
    </div>
    <div class="hero-stats">
      <div>
        <div class="hero-stat-val">{total_conversations}</div>
        <div class="hero-stat-label">Sessions</div>
      </div>
      <div>
        <div class="hero-stat-val">{len(knowledge_base)}</div>
        <div class="hero-stat-label">KB Entries</div>
      </div>
      <div>
        <div class="hero-stat-val">{confidence_pct}%</div>
        <div class="hero-stat-label">Confidence</div>
      </div>
    </div>
  </div>

  <div style="display:flex;flex-direction:column;gap:12px;align-items:flex-end;">
    <div style="background:rgba(0,212,255,0.05);border:1px solid rgba(0,212,255,0.12);
                border-radius:20px;padding:20px 24px;width:100%;max-width:300px;">
      <div style="font-size:11px;color:#00d4ff;font-weight:700;letter-spacing:1px;
                  text-transform:uppercase;margin-bottom:12px;">Tech Stack</div>
      <span class="tech-tag tag-cyan">sentence-transformers</span>
      <span class="tech-tag tag-purple">MiniLM-L6-v2</span>
      <span class="tech-tag tag-green">BLEU eval</span>
      <span class="tech-tag tag-pink">cosine similarity</span>
      <span class="tech-tag tag-cyan">scikit-learn</span>
      <span class="tech-tag tag-purple">streamlit</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# METRICS
# =========================================================
bleu_display = str(st.session_state.bleu_score) if st.session_state.bleu_score is not None else "—"
conf_display = f"{confidence_pct}%" if st.session_state.last_confidence else "—"
msgs_display = str(len(st.session_state.chat))

st.markdown(f"""
<div class="metric-strip">
  <div class="metric-card cyan">
    <div class="metric-icon">💬</div>
    <div class="metric-value">{total_conversations}</div>
    <div class="metric-label">Conversations</div>
    <div class="metric-sub">User ↔️ AI sessions</div>
  </div>
  <div class="metric-card purple">
    <div class="metric-icon">📊</div>
    <div class="metric-value">{bleu_display}</div>
    <div class="metric-label">BLEU Score</div>
    <div class="metric-sub">Response quality metric</div>
  </div>
  <div class="metric-card green">
    <div class="metric-icon">🎯</div>
    <div class="metric-value">{conf_display}</div>
    <div class="metric-label">Confidence</div>
    <div class="metric-sub">Semantic similarity</div>
  </div>
  <div class="metric-card pink">
    <div class="metric-icon">⚡</div>
    <div class="metric-value">{msgs_display}</div>
    <div class="metric-label">Messages</div>
    <div class="metric-sub">Total in session</div>
  </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# MAIN GRID
# =========================================================
left_col, right_col = st.columns([2.2, 1], gap="large")

# =========================================================
# LEFT COLUMN - CHAT PANEL
# =========================================================
with left_col:
    st.markdown("""
    <div class="chat-panel">
      <div class="chat-panel-header">
        <div class="chat-panel-title">
          <div class="status-dot"></div>
          NexusAI Support Agent
        </div>
        <div style="font-size:11px;color:#3a4a60;font-weight:600;
                    text-transform:uppercase;letter-spacing:0.5px;">
          Semantic RAG · Real-time
        </div>
      </div>
      <div class="chat-panel-body">
    """, unsafe_allow_html=True)

    user_input = st.text_input(
        "Your message",
        placeholder="e.g. How long does a refund take?",
        label_visibility="collapsed"
    )

    c1, c2, c3 = st.columns([3, 1.2, 1.2], gap="small")

    with c1:
        send = st.button("⚡ Send Message", key="send_btn", use_container_width=True)

    with c2:
        clear = st.button("🗑 Clear", key="clear_btn", use_container_width=True)

    with c3:
        bleu_btn = st.button("📊 BLEU", key="bleu_btn", use_container_width=True)

    if clear:
        st.session_state.chat = []
        st.session_state.bleu_score = None
        st.session_state.last_confidence = None
        st.rerun()

    if bleu_btn:
        st.session_state.bleu_score = calculate_bleu()
        st.rerun()

    if send and user_input.strip():
        with st.spinner("Searching knowledge base..."):
            response, conf = retrieve_context(user_input)

        st.session_state.chat.append({
            "role": "You",
            "text": user_input,
            "time": get_timestamp()
        })
        st.session_state.chat.append({
            "role": "AI",
            "text": response,
            "time": get_timestamp()
        })
        st.session_state.last_confidence = conf
        st.rerun()

    # CHAT WINDOW INSIDE SAME TOP BOX
    st.markdown('<div class="chat-window-wrap">', unsafe_allow_html=True)
    chat_h = 520
    components.html(
        build_chat_html(st.session_state.chat),
        height=chat_h,
        scrolling=False
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # CLOSE CHAT PANEL ONLY AFTER CHAT WINDOW
    st.markdown("""
      </div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# RIGHT COLUMN
# =========================================================
with right_col:
    conf_val = round(float(st.session_state.last_confidence), 3) if st.session_state.last_confidence else 0
    conf_pct = int(conf_val * 100)
    conf_text = f"{conf_val}" if st.session_state.last_confidence else "—"

    st.markdown(f"""
    <div class="side-card">
      <div class="side-card-title">🎯 Retrieval Confidence</div>
      <div class="conf-value">{conf_text}</div>
      <div class="conf-label">Cosine Similarity Score</div>
      <div class="conf-bar-wrap" style="margin-top:12px;">
        <div class="conf-bar-fill" style="width:{conf_pct}%;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;
                  margin-top:6px;font-size:10px;color:#3a4a60;">
        <span>0.0 — Low</span><span>1.0 — Exact</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="side-card">
      <div class="side-card-title">📊 BLEU Evaluation</div>
    """, unsafe_allow_html=True)

    if st.button("Run BLEU Evaluation", key="bleu_side_btn", use_container_width=True):
        st.session_state.bleu_score = calculate_bleu()
        st.success("✓ Evaluation complete")

    if st.session_state.bleu_score is not None:
        b = float(st.session_state.bleu_score)
        st.metric("Score", st.session_state.bleu_score)
        st.progress(min(b, 1.0))
    else:
        st.info("Chat first, then evaluate.")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="side-card">
      <div class="side-card-title">📥 Export</div>
    """, unsafe_allow_html=True)

    st.download_button(
        label="⬇ Download CSV Report",
        data=generate_report(),
        file_name=f"nexusai_chat_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
        key="dl_btn",
        use_container_width=True
    )

    st.markdown("</div>", unsafe_allow_html=True)

    total_m = len(st.session_state.chat)
    last_user = next((m["text"] for m in reversed(st.session_state.chat) if m["role"] == "You"), None)
    last_ai = next((m["text"] for m in reversed(st.session_state.chat) if m["role"] == "AI"), None)

    st.markdown(f"""
    <div class="side-card">
      <div class="side-card-title">📌 Session Summary</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px;">
        <div style="background:rgba(255,255,255,0.03);border-radius:10px;padding:10px;">
          <div style="font-size:20px;font-weight:700;color:white;
                      font-family:'JetBrains Mono',monospace;">{total_conversations}</div>
          <div style="font-size:10px;color:#5a6880;text-transform:uppercase;
                      letter-spacing:0.5px;margin-top:2px;">Exchanges</div>
        </div>
        <div style="background:rgba(255,255,255,0.03);border-radius:10px;padding:10px;">
          <div style="font-size:20px;font-weight:700;color:white;
                      font-family:'JetBrains Mono',monospace;">{total_m}</div>
          <div style="font-size:10px;color:#5a6880;text-transform:uppercase;
                      letter-spacing:0.5px;margin-top:2px;">Messages</div>
        </div>
      </div>
    """, unsafe_allow_html=True)

    if last_user:
        st.markdown(f"""
        <div style="margin-bottom:8px;">
          <div style="font-size:10px;color:#5a6880;text-transform:uppercase;
                      letter-spacing:0.5px;margin-bottom:4px;">Last query</div>
          <div style="background:rgba(0,212,255,0.06);border:1px solid rgba(0,212,255,0.12);
                      border-radius:10px;padding:10px 12px;font-size:12px;color:#93c5fd;">
            {html.escape(last_user)}
          </div>
        </div>
        """, unsafe_allow_html=True)

    if last_ai:
        st.markdown(f"""
        <div>
          <div style="font-size:10px;color:#5a6880;text-transform:uppercase;
                      letter-spacing:0.5px;margin-bottom:4px;">Last response</div>
          <div style="background:rgba(0,212,127,0.06);border:1px solid rgba(0,212,127,0.12);
                      border-radius:10px;padding:10px 12px;font-size:12px;color:#6ee7b7;">
            {html.escape(last_ai)}
          </div>
        </div>
        """, unsafe_allow_html=True)

    if not last_user:
        st.info("No session data yet.")

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# CLOSE PAGE WRAP
# =========================================================
st.markdown("</div>", unsafe_allow_html=True)