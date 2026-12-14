import io
import re
import sys
from pathlib import Path
import pandas as pd

# The code of the product is in src/: the demo only calls it
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import (normalize_text, predict_topics, split_review, split_full_text, text_for_sentiment,
                      sentiment_model, sentiment_vectorizer, HIGH_POSITIVE)
from report import READABLE_NAMES

# Turns whatever the hotel gives us into the two lists the report needs (one negative and one positive
# text per review). Two kinds of review:
#   Booking blocks: the guest already wrote what they liked and disliked in two fields -> used as they are
#   one text (Google, TripAdvisor...): the fixed rule splits it into pieces and Model 2 decides, for
#   each piece, whether it is praise or criticism (split_full_text in src/pipeline.py)
# A file can mix the two: a row with liked / disliked is read as blocks, a row with only a text as one text.

# Column names we accept (compared in lowercase, with "_" read as a space). The first match wins.
COLUMNS = {
    "liked": ["liked", "positive", "positive review", "positive text", "pros", "what you liked"],
    "disliked": ["disliked", "negative", "negative review", "negative text", "cons", "what you disliked"],
    "text": ["text", "review text", "text if unknown", "comment", "comments", "content", "review"],
    "score": ["score", "rating", "reviewer score", "review score", "guest score"],
    "hotel_name": ["hotel name", "hotel", "property", "property name"],
}

def simple(name):
    return re.sub(r"\s+", " ", str(name).replace("_", " ")).strip().lower()

def find_columns(df):
    """{our name: column of the file} for the columns we recognise. A column made only of numbers is never
    taken as a text (in our Swiss files "review" is the number of the review)."""
    found = {}
    by_simple = {simple(c): c for c in df.columns}
    for ours, accepted in COLUMNS.items():
        for name in accepted:
            column = by_simple.get(name)
            if column is None or column in found.values():
                continue
            if ours in ["liked", "disliked", "text"]:
                values = df[column].astype(str).str.strip()
                values = values[values != ""]
                if len(values) > 0 and values.str.fullmatch(r"[\d.,]+").all():
                    continue
            found[ours] = column
            break
    return found

def read_table(uploaded_name, data):
    """Read a CSV (comma or semicolon, as Excel writes it in Switzerland) or an Excel file; all as text."""
    if uploaded_name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data), dtype=str).fillna("")
    for encoding in ["utf-8-sig", "latin-1"]:
        try:
            return pd.read_csv(io.BytesIO(data), sep=None, engine="python", dtype=str,
                               keep_default_na=False, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("The file could not be read: save it as CSV (UTF-8) or Excel")

def reviews_from_table(df):
    """One dictionary per review: kind ("blocks" or "one text"), liked, disliked, text, score.
    Empty rows are skipped. Raises ValueError if the file has no column we can use."""
    cols = find_columns(df)
    if not any(c in cols for c in ["liked", "disliked", "text"]):
        raise ValueError("No review column found. Use the columns liked and disliked (Booking) "
                         "or text (one text per review, e.g. Google).")
    get = lambda row, ours: str(row[cols[ours]]).strip() if ours in cols else ""
    reviews = []
    for _, row in df.iterrows():
        liked, disliked, text = get(row, "liked"), get(row, "disliked"), get(row, "text")
        score = pd.to_numeric(get(row, "score").replace(",", "."), errors="coerce")
        if liked or disliked:
            reviews.append({"kind": "blocks", "liked": liked, "disliked": disliked, "text": "", "score": score})
        elif text:
            reviews.append({"kind": "one text", "liked": "", "disliked": "", "text": text, "score": score})
    hotel = ""
    if "hotel_name" in cols:
        names = [n for n in df[cols["hotel_name"]].astype(str).str.strip().unique() if n]
        if len(names) == 1:
            hotel = names[0]
    return reviews, hotel

def reviews_from_paste(text):
    """Reviews pasted in a box: one review per block, blocks separated by an empty line."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    return [{"kind": "one text", "liked": "", "disliked": "", "text": b, "score": float("nan")} for b in blocks]

def texts_for_report(reviews):
    """The negative and the positive text of each review, as make_report wants them."""
    negative, positive = [], []
    for r in reviews:
        if r["kind"] == "blocks":
            negative.append(r["disliked"])
            positive.append(r["liked"])
        else:
            neg, pos, _, _ = split_full_text(r["text"])
            negative.append(neg)
            positive.append(pos)
    return negative, positive

def read_pieces(text):
    """How Roomor reads ONE review written as one text: the pieces of the fixed rule, each with the side
    chosen by Model 2 (P(positive) and "praise" / "criticism") and the topics Model 1 finds in it.
    Same steps as split_full_text."""
    pieces = split_review(text)
    if not pieces:
        return []
    p_positive = sentiment_model.predict_proba(
        sentiment_vectorizer.transform([text_for_sentiment(p) for p in pieces]))[:, 1]
    topics = predict_topics([normalize_text(p) for p in pieces])
    return [{"piece": piece, "p_positive": float(p),
             "side": "praise" if p >= HIGH_POSITIVE else "criticism",   # as route_pieces (0.50 / 0.50)
             "topics": [READABLE_NAMES[t] for t in found]}
            for piece, p, found in zip(pieces, p_positive, topics)]
