import csv
import html
import math
import sys
import tempfile
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_FOLDER))
from reviews_input import read_table, reviews_from_table, reviews_from_paste, texts_for_report, read_pieces
from pipeline import DATA_FOLDER
from report import make_report, MIN_GAP, MIN_CRITICS
from pdf_report import build_pdf, criticism_table, criticism_figure, RECOMMENDED_REVIEWS

# Live demo of Roomor: a hotel's reviews go in, "where to look first" and "what to protect" come out.
# Everything is computed by the saved models (models/) through the same functions as the report and the
# PDF (src/report.py, src/pdf_report.py): the demo adds only the input and the page.
# Use (from the main folder):   streamlit run app/app.py

EXAMPLES = DATA_FOLDER / "swiss_test_set_booking.csv"   # not on GitHub: the examples appear only if it is there
LOG = APP_FOLDER / "requests_log.csv"                   # numbers only, never the review texts
SAGE, WALNUT, MUTED = "#55633F", "#7A5C46", "#6B625B"

st.set_page_config(page_title="Roomor: what to fix first", layout="centered")
st.markdown(f"""
<style>
  .block-container {{ max-width: 860px; padding-top: 2.2rem; }}
  h1, h2, h3 {{ letter-spacing: -0.01em; }}
  .lead {{ font-size: 1.1rem; color: {MUTED}; margin-top: -0.6rem; }}
  .summary {{ background: #EEE7DD; border-radius: 6px; padding: 0.9rem 1.1rem; margin: 0.6rem 0 1.2rem; }}
  .quote {{ border-left: 3px solid {WALNUT}; padding: 0.15rem 0 0.15rem 0.8rem; margin: 0.35rem 0;
            font-style: italic; }}
  .quote.praise {{ border-left-color: {SAGE}; }}
  .piece {{ padding-bottom: 1px; }}
  .piece.criticism {{ border-bottom: 3px solid {WALNUT}; }}
  .piece.praise {{ border-bottom: 3px dotted {SAGE}; }}
  .tag {{ font-size: 0.78rem; color: {MUTED}; margin: 0 0.5rem 0 0.25rem; white-space: nowrap; }}
  .review {{ line-height: 2.0; margin-bottom: 0.9rem; }}
  .small {{ font-size: 0.85rem; color: {MUTED}; }}
</style>""", unsafe_allow_html=True)

st.title("Roomor")
st.markdown('<p class="lead">Upload your guest reviews. Roomor tells you which complaints cost you the most '
            'score points compared with the average hotel, and which strengths to protect.</p>',
            unsafe_allow_html=True)

# ---------- Input ----------

TEMPLATE = pd.DataFrame({"hotel_name": ["", ""], "score": ["", ""],
                         "liked": ["(Booking) what the guest liked", ""],
                         "disliked": ["(Booking) what the guest disliked", ""],
                         "text": ["", "(Google, TripAdvisor...) the whole review as one text"]})

reviews, hotel, source = [], "", ""
mode = st.radio("Your reviews", ["Upload a file", "Paste reviews", "Example hotels"], horizontal=True,
                label_visibility="collapsed")

if mode == "Upload a file":
    uploaded = st.file_uploader("CSV or Excel file with one review per row", type=["csv", "xlsx"])
    st.markdown(
        '<p class="small">Booking.com reviews: columns <b>liked</b> and <b>disliked</b>. '
        'Reviews written as one text (Google, TripAdvisor): column <b>text</b>. '
        'Optional: <b>score</b> and <b>hotel_name</b>. A file can mix both kinds.</p>', unsafe_allow_html=True)
    st.download_button("Download an empty template", TEMPLATE.to_csv(index=False).encode("utf-8"),
                       "roomor_template.csv", "text/csv")
    if uploaded is not None:
        try:
            reviews, hotel = reviews_from_table(read_table(uploaded.name, uploaded.getvalue()))
            source = "file"
        except ValueError as error:
            st.error(str(error))

elif mode == "Paste reviews":
    with st.form("paste"):
        pasted = st.text_area("Reviews written as one text: one review per block, an empty line between reviews",
                              height=200)
        if st.form_submit_button("Read the reviews"):
            st.session_state["pasted"] = pasted
    if st.session_state.get("pasted", "").strip():
        reviews = reviews_from_paste(st.session_state["pasted"])
        source = "pasted text"

else:
    if EXAMPLES.exists():
        examples = pd.read_csv(EXAMPLES, encoding="utf-8-sig", keep_default_na=False)
        names = list(dict.fromkeys(examples["hotel_name"]))
        choice = st.selectbox("Ten Swiss hotels, 30 Booking.com reviews each (never seen by the models)",
                              ["Choose a hotel"] + names)
        if choice != "Choose a hotel":
            rows = examples[examples["hotel_name"] == choice]
            rows = rows[["hotel_name", "score", "liked", "disliked", "text_if_unknown"]]
            reviews, hotel = reviews_from_table(rows.rename(columns={"text_if_unknown": "text"}))
            source = "example"
    else:
        st.markdown('<p class="small">The example hotels are not included in this copy of the demo.</p>',
                    unsafe_allow_html=True)

if not reviews:
    st.stop()

# ---------- Report ----------

@st.cache_data(show_spinner=False)
def analyse(reviews_key):
    """make_report and the chart table, computed once for the same reviews."""
    rows = [dict(zip(["kind", "liked", "disliked", "text", "score"], r)) for r in reviews_key]
    negative, positive = texts_for_report(rows)
    return make_report(negative, positive), criticism_table(negative), negative, positive

key = tuple((r["kind"], r["liked"], r["disliked"], r["text"], r["score"]) for r in reviews)
with st.spinner("Reading the reviews..."):
    report, crit, negative, positive = analyse(key)

st.divider()
hotel = st.text_input("Hotel", value=hotel or "Your hotel")
n = report["n_reviews"]
n_blocks = sum(r["kind"] == "blocks" for r in reviews)
n_text = n - n_blocks
scores = [r["score"] for r in reviews if not math.isnan(r["score"])]
fix, protect = report["fix_first"], report["protect"]

read = f"{n} reviews read"
if n_blocks and n_text:
    read += f": {n_blocks} from Booking (liked / disliked), {n_text} written as one text"
elif n_text:
    read += ", written as one text"
else:
    read += " from Booking (liked / disliked)"
if scores:
    scale = 5 if max(scores) <= 5 else 10
    read += f". Average guest score {sum(scores) / len(scores):.1f} / {scale}"
st.markdown(f"**{read}.**")

lines = []
if fix:
    first = fix[0]
    lines.append(f"<b>Look first at {html.escape(first['name'])}.</b> {first['share']:.0%} of reviews criticize it, "
                 f"against {first['average']:.0%} in the average hotel.")
    if len(fix) > 1:
        lines.append("Also clearly above the average hotel: "
                     + ", ".join(html.escape(r["name"]) for r in fix[1:3]) + ".")
else:
    lines.append("<b>No topic is criticized clearly more than in the average hotel.</b>")
if protect:
    lines.append(f"<b>Protect {html.escape(protect[0]['name'])}:</b> praised in {protect[0]['share']:.0%} of "
                 "reviews, it is the strength worth the most score points.")
if n < RECOMMENDED_REVIEWS:
    lines.append(f"<span class='small'>Based on {n} reviews the ranking is indicative: we recommend at least "
                 f"{RECOMMENDED_REVIEWS} reviews from the last 12 to 18 months.</span>")
if n_text:
    lines.append("<span class='small'>Reviews written as one text are less reliable: Roomor first has to guess "
                 "which sentences are praise and which are criticism (see the last section).</span>")
st.markdown('<div class="summary">' + "<br>".join(lines) + "</div>", unsafe_allow_html=True)

st.header("Where to look first")
st.markdown(f'<p class="small">Topics that guests criticize clearly more often than in the average hotel '
            f'(at least {MIN_GAP:.0%} more, and at least {MIN_CRITICS} reviews), ordered by the score points they '
            'cost compared with the average hotel.</p>', unsafe_allow_html=True)
if fix:
    st.dataframe(pd.DataFrame([{
        "Topic": r["name"],
        "Reviews that criticize it": f"{r['n_critics']} ({r['share']:.0%})",
        "Average hotel": f"{r['average']:.0%}",
        "Score points vs average": f"{r['extra_points']:+.2f}",
    } for r in fix]), hide_index=True, width="stretch")
else:
    st.markdown("No topic is clearly worse than in the average hotel.")
figure = criticism_figure(crit, [r["topic"] for r in fix])
st.pyplot(figure, width="stretch")
plt.close(figure)
st.markdown('<p class="small">Average hotel: 1,269 hotels and 432,531 Booking.com reviews Roomor learned from. '
            'Topics in bold are in the list above.</p>', unsafe_allow_html=True)

for r in fix:
    if r["examples"]:
        st.subheader(f"What guests wrote: {r['name']}")
        for example in r["examples"]:
            st.markdown(f'<div class="quote">"{html.escape(example)}"</div>', unsafe_allow_html=True)

st.header("What to protect")
if protect:
    st.dataframe(pd.DataFrame([{"Strength": r["name"], "Reviews that praise it": f"{r['share']:.0%}",
                                "Score points": f"{r['points']:+.2f}"} for r in protect]),
                 hide_index=True, width="stretch")
    for r in protect:
        for example in r["examples"]:
            st.markdown(f'<div class="quote praise">"{html.escape(example)}"</div>', unsafe_allow_html=True)

# ---------- How Roomor read the reviews written as one text (Model 2 at work) ----------

if n_text:
    st.header("How Roomor read the reviews written as one text")
    st.markdown(
        f'<p class="small">Each review is cut into pieces. Our sentiment model decides whether each piece is '
        f'<span class="piece criticism">criticism</span> or <span class="piece praise">praise</span>, '
        'and the topic model finds what it is about. Booking reviews do not need this step: '
        'the guest already wrote what they liked and disliked in two separate fields.</p>', unsafe_allow_html=True)
    one_text = [r for r in reviews if r["kind"] == "one text"]
    shown = one_text if len(one_text) <= 8 else one_text[:8]
    for r in shown:
        parts = []
        for p in read_pieces(r["text"]):
            label = p["side"] + (": " + ", ".join(p["topics"]) if p["topics"] else "")
            parts.append(f'<span class="piece {p["side"]}">{html.escape(p["piece"])}</span>'
                         f'<span class="tag">{html.escape(label)}</span>')
        st.markdown('<div class="review">' + " ".join(parts) + "</div>", unsafe_allow_html=True)
    if len(one_text) > len(shown):
        st.markdown(f'<p class="small">First {len(shown)} of {len(one_text)} reviews.</p>', unsafe_allow_html=True)

# ---------- PDF and limits ----------

st.divider()

@st.cache_data(show_spinner=False)
def pdf_bytes(hotel_name, negative, positive, average, source_label):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "report.pdf"
        build_pdf(path, hotel_name, "", list(negative), list(positive), average, source=source_label)
        return path.read_bytes()

average = (sum(scores) / len(scores)) if scores and max(scores) > 5 else None
st.download_button("Download the report as PDF",
                   pdf_bytes(hotel, tuple(negative), tuple(positive), average,
                             "reviews" if n_text else "Booking.com reviews"),
                   f"Roomor_report_{''.join(c if c.isalnum() else '_' for c in hotel)}.pdf", "application/pdf")

st.markdown(
    '<p class="small"><b>How to read it.</b> A list of where to look first, with the evidence; not an order. '
    'Guests who criticize a topic give lower scores on average, but fixing it does not guarantee a higher score. '
    'Roomor counts the topic, not always the judgment: praise written in the "disliked" field can be counted as a '
    'criticism, so read the examples. On 10 Swiss hotels checked by hand, the first topic matched our reading in '
    '5 of 10 hotels with Booking reviews and in 1 of 10 with reviews written as one text. English reviews only.</p>',
    unsafe_allow_html=True)

# One line per request, numbers only: how the demo is used, never what guests wrote
signature = (source, n, n_blocks, tuple(r["topic"] for r in fix))
if st.session_state.get("logged") != signature:
    st.session_state["logged"] = signature
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["time", "source", "reviews", "booking", "one_text", "fix_first"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), source, n, n_blocks, n_text,
                         "; ".join(r["name"] for r in fix)])
