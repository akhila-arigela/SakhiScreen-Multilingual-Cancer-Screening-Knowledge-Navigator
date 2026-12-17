"""SakhiScreen: multilingual retrieval over English source cards."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.retrieval import build, get_threshold, keyword_rank, rank


st.set_page_config(page_title="SakhiScreen", page_icon="🔎", layout="wide")

st.markdown(
    """
    <style>
      :root { --ink:#183b35; --muted:#60736e; --teal:#147d70; --line:#dce8e4; --wash:#f3f8f6; }
      .stApp { background: linear-gradient(180deg,#f6faf8 0,#ffffff 380px); color:var(--ink); }
      [data-testid="stMainBlockContainer"] { max-width:1180px; padding-top:2rem; padding-bottom:3rem; }
      .brand-row { display:flex; align-items:center; gap:.7rem; margin-bottom:.6rem; }
      .brand-mark { width:2.6rem; height:2.6rem; display:grid; place-items:center; border-radius:14px;
        background:#dff1eb; color:#147d70; font-size:1.3rem; }
      .brand-name { color:#183b35; font-weight:750; font-size:1rem; letter-spacing:.02em; }
      .eyebrow { color:#147d70; font-weight:700; text-transform:uppercase; letter-spacing:.12em; font-size:.74rem; }
      .hero-title { color:#183b35; font-size:clamp(2rem,4vw,3rem); line-height:1.08; font-weight:760;
        letter-spacing:-.04em; margin:.25rem 0 .8rem; }
      .hero-copy { color:#60736e; font-size:1.04rem; max-width:730px; line-height:1.65; }
      .trust-strip { display:flex; flex-wrap:wrap; gap:.55rem; margin:1rem 0 1.25rem; }
      .trust-pill { border:1px solid #dce8e4; border-radius:99px; background:#fff; padding:.35rem .7rem;
        color:#36544d; font-size:.82rem; }
      .section-label { color:#183b35; font-weight:700; font-size:1.05rem; }
      .result-intro { color:#60736e; margin-top:-.35rem; margin-bottom:.9rem; }
      [data-testid="stVerticalBlockBorderWrapper"] { border-color:#dce8e4 !important; border-radius:15px !important; }
      div.stButton > button[kind="primaryFormSubmit"], div.stFormSubmitButton > button {
        background:#147d70; border-color:#147d70; border-radius:10px; min-height:2.8rem; font-weight:650;
      }
      div.stButton > button:hover, div.stFormSubmitButton > button:hover { background:#0d655b; border-color:#0d655b; }
      [data-testid="stMetric"] { background:#f3f8f6; padding:.8rem 1rem; border-radius:12px; }
      .small-note { color:#60736e; font-size:.86rem; line-height:1.55; }
      @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] { padding-left:1rem; padding-right:1rem; padding-top:1.2rem; }
        [data-testid="stHorizontalBlock"] { flex-direction:column; gap:1rem; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] { width:100% !important; flex:1 1 100% !important; }
      }
    </style>
    <div class="brand-row"><div class="brand-mark">⌕</div><div class="brand-name">SakhiScreen</div></div>
    <div class="eyebrow">Source-led health information</div>
    <div class="hero-title">Find screening information<br>in your language.</div>
    <div class="hero-copy">Search a small library of public, English-language cancer screening cards using a question in English, Hindi, Telugu or Marathi.</div>
    <div class="trust-strip"><span class="trust-pill">Param 2 semantic search</span><span class="trust-pill">Original public sources</span><span class="trust-pill">No generated answers</span></div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Educational information only. Result cards are in English, and similarity is a relevance signal, "
    "not medical certainty. This prototype does not diagnose or provide clinical triage."
)
st.caption(
    "Use general questions only. Do not enter names, patient details, reports or other private information. "
    "A submitted question is sent to the configured Param 2 Embedding API for search."
)

examples = {
    "Write my own question": "",
    "English · screening results": "Does an abnormal screening result mean that someone has cancer?",
    "हिन्दी · लक्षण न हों": "मुझे कोई लक्षण नहीं हैं, फिर भी कैंसर की जांच क्यों करवानी चाहिए?",
    "తెలుగు · HPV టీకా": "HPV టీకా తీసుకున్న తర్వాత కూడా గర్భాశయ ముఖద్వార క్యాన్సర్ పరీక్ష అవసరమా?",
    "मराठी · तपासणी कुठे": "सरकारी आरोग्य केंद्रात कर्करोग तपासणी कुठे मिळेल?",
}

if "question" not in st.session_state:
    st.session_state.question = examples["Write my own question"]

def set_example():
    st.session_state.question = examples[st.session_state.example_choice]


st.markdown('<div class="section-label">Ask a general question</div>', unsafe_allow_html=True)
st.selectbox(
    "Choose a multilingual example, or write your own",
    list(examples),
    key="example_choice",
    on_change=set_example,
)
with st.form("search_form"):
    question = st.text_area(
        "Your question",
        key="question",
        max_chars=600,
        height=105,
        placeholder="For example: What can an abnormal screening result mean?",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("⌕  Search source cards", type="primary", use_container_width=True)

if submitted:
    if not question.strip():
        st.error("Enter a general screening information question to search.")
    else:
        try:
            cards, client, matrix = build()
            query_vector = client.embed([question.strip()], query=True)[0]
            semantic_matches = rank(cards, matrix, query_vector, k=3)
            threshold = get_threshold()
            keyword_matches = keyword_rank(cards, question, k=3)

            st.divider()
            st.markdown("## Search results")
            st.markdown(
                '<div class="result-intro">Both methods search the same English knowledge cards. '
                'Semantic scores show relevance, not confidence or a diagnosis.</div>',
                unsafe_allow_html=True,
            )
            semantic_col, keyword_col = st.columns([1.15, 1], gap="large")

            with semantic_col:
                st.markdown("### Semantic search")
                st.caption("Param 2 Embedding · cosine relevance · up to 3 cards")
                visible_matches = [
                    (card, score)
                    for card, score in semantic_matches
                    if threshold is None or score >= threshold
                ]
                if not visible_matches:
                    st.info("No cards met the configured relevance threshold. Try a broader or more specific general question.")
                for position, (card, score) in enumerate(visible_matches, start=1):
                    with st.container(border=True):
                        st.caption(f"{position:02d}  ·  {card['category']}  ·  Relevance {score:.3f}")
                        st.markdown(f"**{card['title']}**")
                        st.write(card["body"])
                        st.markdown(f"Source: [{card['source']}]({card['url']}) ↗")

            with keyword_col:
                st.markdown("### Keyword search")
                st.caption("Exact token overlap · same cards · no translation")
                if not keyword_matches:
                    st.info("No exact keyword matches found. This baseline does not translate or transliterate.")
                for position, (card, overlap) in enumerate(keyword_matches, start=1):
                    with st.container(border=True):
                        st.caption(f"{position:02d}  ·  {card['category']}  ·  {overlap} matching token{'s' if overlap != 1 else ''}")
                        st.markdown(f"**{card['title']}**")
                        st.write(card["body"])
                        st.markdown(f"Source: [{card['source']}]({card['url']}) ↗")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
            st.caption("Check local configuration and event API access. No alternate model is used.")

st.divider()
st.markdown(
    '<div class="small-note"><b>About these results</b><br>'
    'SakhiScreen retrieves existing, author-prepared English cards and displays their public sources. '
    'It does not generate answers, translate content, diagnose, triage or recommend individual care. '
    'Cards require qualified review before real-world use.</div>',
    unsafe_allow_html=True,
)
