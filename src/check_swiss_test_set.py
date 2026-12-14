import ast
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from pipeline import (ROOT, DATA_FOLDER, MODELS_FOLDER, TOPICS, normalize_text, clean_negative, clean_positive,
                      topics_of_many_texts, make_windows, split_review, route_pieces, split_full_text)
from report import (make_report, load_weights, READABLE_NAMES, EXCLUDED_FROM_FIX_FIRST,
                    MIN_GAP, MIN_CRITICS, N_TOP)

# Test of the whole product on the Swiss test set: 10 hotels x 30 Booking reviews (copied by hand),
# with the topics of each review labelled by hand (pre-labelled by an AI model, reviewed by us).
# The labels say, for each review, which of the 21 topics the guest CRITICIZES (Neg_) and PRAISES (Pos_),
# by MEANING: praise written in the "disliked" field is a Pos_ label.
# Four checks:
#   1. Topics: Model 1 (+ fixed rule) against the hand labels           -> F1, wrong and missed criticisms
#   2. Fixed rule: side of each piece against the Booking blocks         -> % of pieces on the right side
#   3. Score: predicted mean score of each hotel against the true one    -> error per hotel
#   4. Report: Fix first / Protect of the product against the same rule applied to the hand labels
# DistilBERT (optional): the same checks with DistilBERT in place of Model 1 for the topics (Model 2 and
# the fixed rule do not change). DistilBERT runs on Google Colab, so it takes two rounds:
#   1st run: the script writes data/swiss_windows.csv (all the windows of text the product reads);
#            notebooks/distilbert_swiss_test.ipynb turns it into data/distilbert8_swiss_probs.csv
#   2nd run: with that file, plus data/hrast_val.csv (src/export_split.py) and data/distilbert8_val_probs.csv
#            (from Drive) to choose the thresholds, DistilBERT is added to all the checks.
#   The thresholds are chosen on the HRAST validation set, with the same rule as experiments/compare_distilbert.py:
#   nothing is chosen on the Swiss reviews.
# Input:  data/swiss_test_set_booking.csv and data/swiss_test_labels.xlsx (not on GitHub: review texts)
# Output: results/swiss_test_methods.csv, results/swiss_test_topics.csv, results/swiss_test_hotels.csv
#         (numbers only, no review text)
# Use:    python src/check_swiss_test_set.py

RESULTS_FOLDER = ROOT / "results"
TRAIN_MEAN = 8.372      # baseline of impact_full.py: mean score of the train reviews (as in explain_hotel.py)

# ---------- Load reviews and labels ----------

reviews = pd.read_csv(DATA_FOLDER / "swiss_test_set_booking.csv", encoding="utf-8-sig", keep_default_na=False)
labels = pd.read_excel(DATA_FOLDER / "swiss_test_labels.xlsx", sheet_name="Etichette")
labels = labels[["hotel_id", "review"] + ["Neg_" + t for t in TOPICS] + ["Pos_" + t for t in TOPICS]]
df = reviews.merge(labels, on=["hotel_id", "review"], how="left", validate="one_to_one")
if df["Neg_Clean"].isna().any():
    raise ValueError("Some reviews have no labels")

true_neg = df[["Neg_" + t for t in TOPICS]].to_numpy().astype(int)   # 300 rows x 21 topics
true_pos = df[["Pos_" + t for t in TOPICS]].to_numpy().astype(int)
known = (df["fields_known"] == "yes").to_numpy()   # False: the review was copied as one text only

hotel_ids = list(dict.fromkeys(df["hotel_id"]))     # the 10 hotels, in the order of the file
hotel_names = dict(zip(df["hotel_id"], df["hotel_name"]))
print(f"Swiss test set: {len(df)} reviews, {len(hotel_ids)} hotels, "
      f"{known.sum()} with liked / disliked known, mean score {df['score'].mean():.2f}")

# Each review as ONE text (like on Google): the two Booking blocks on two lines
full_texts = [t if not k else "\n".join(x for x in [good, bad] if x != "")
              for good, bad, t, k in zip(df["liked"], df["disliked"], df["text_if_unknown"], known)]

# ---------- The ways to get the negative and the positive text of each review ----------

rule_out = [split_full_text(t) for t in full_texts]       # fixed rule + Model 2
rule_neg = [o[0] for o in rule_out]
rule_pos = [o[1] for o in rule_out]

# A) Booking blocks: disliked -> negative, liked -> positive (fixed rule only for the reviews without blocks)
booking_neg = [bad if k else r for bad, k, r in zip(df["disliked"], known, rule_neg)]
booking_pos = [good if k else r for good, k, r in zip(df["liked"], known, rule_pos)]

def topic_table(neg_texts, pos_texts):
    """Model 1 on the negative and on the positive texts -> two 0/1 tables (reviews x topics)."""
    neg = topics_of_many_texts([clean_negative(t) for t in neg_texts])
    pos = topics_of_many_texts([clean_positive(t) for t in pos_texts])
    return (np.array([[1 if t in x else 0 for t in TOPICS] for x in neg]),
            np.array([[1 if t in x else 0 for t in TOPICS] for x in pos]))

# Baseline: the keywords written by hand in topic_model.py. They are read from the file with ast
# (importing topic_model.py would train Model 1 again)
source = (ROOT / "src" / "topic_model.py").read_text(encoding="utf-8")
KEYWORDS = None
for node in ast.parse(source).body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "KEYWORDS":
        KEYWORDS = ast.literal_eval(node.value)

def keyword_table(neg_texts, pos_texts):
    """Keyword baseline: a topic is 1 if the (cleaned) text contains one of its keywords as a whole word."""
    def one_side(texts):
        rows = []
        for text in texts:
            words = " " + text.lower() + " "
            rows.append([1 if any(" " + normalize_text(k).lower() + " " in words for k in KEYWORDS[t]) else 0
                         for t in TOPICS])
        return np.array(rows)
    return (one_side([clean_negative(t) for t in neg_texts]),
            one_side([clean_positive(t) for t in pos_texts]))

methods = {
    "Model 1 on Booking blocks": topic_table(booking_neg, booking_pos),
    "Fixed rule + Model 1 (one text)": topic_table(rule_neg, rule_pos),
    "Baseline: keywords on Booking blocks": keyword_table(booking_neg, booking_pos),
    "Baseline: one text, all negative": topic_table(full_texts, [""] * len(full_texts)),
}
# The ways the product can read the reviews (the two baselines are only for Check 1)
PRODUCT = {"blocks": "Model 1 on Booking blocks", "one text": "Fixed rule + Model 1 (one text)"}

# ---------- DistilBERT in place of Model 1 (optional, see the top of the file) ----------

BERT_PROBS = DATA_FOLDER / "distilbert8_swiss_probs.csv"
BERT_VAL_PROBS = DATA_FOLDER / "distilbert8_val_probs.csv"
HRAST_VAL = DATA_FOLDER / "hrast_val.csv"

# All the windows that the product reads: the same cleaning and windows as topics_of_many_texts
cleaned_sides = [[clean_negative(t) for t in booking_neg], [clean_positive(t) for t in booking_pos],
                 [clean_negative(t) for t in rule_neg], [clean_positive(t) for t in rule_pos]]
all_windows = sorted({w for side in cleaned_sides for text in side for w in make_windows(text)})

def bert_thresholds():
    """One threshold per topic, chosen on the HRAST validation set (same rule as compare_distilbert.py):
    the candidate 0.05 ... 0.90 with the highest F1, the first one if two are equal."""
    val = pd.read_csv(HRAST_VAL, keep_default_na=False)
    probs = pd.read_csv(BERT_VAL_PROBS, keep_default_na=False)
    if list(val["review"]) != list(probs["review"]):
        raise ValueError("hrast_val.csv and distilbert8_val_probs.csv do not have the same sentences")
    candidates = np.round(np.arange(1, 19) * 0.05, 2)
    result = {}
    for topic in TOPICS:
        f1s = [f1_score(val[topic], (probs[topic] >= t).astype(int), zero_division=0) for t in candidates]
        result[topic] = candidates[int(np.argmax(f1s))]   # argmax keeps the first of equal values
    return result

def bert_table(neg_cleaned, pos_cleaned, probs, thresholds):
    """Like topic_table, but a topic is found if DistilBERT gives at least its threshold in one window."""
    def one_side(texts):
        rows = []
        for text in texts:
            windows = make_windows(text)
            rows.append([1 if any(probs[w][j] >= thresholds[t] for w in windows) else 0
                         for j, t in enumerate(TOPICS)])
        return np.array(rows).reshape(len(texts), len(TOPICS))
    return one_side(neg_cleaned), one_side(pos_cleaned)

if BERT_PROBS.exists() and BERT_VAL_PROBS.exists() and HRAST_VAL.exists():
    table = pd.read_csv(BERT_PROBS, keep_default_na=False)
    probs = {w: row for w, row in zip(table["window"], table[TOPICS].to_numpy())}
    missing = [w for w in all_windows if w not in probs]
    if missing:
        raise ValueError(f"{len(missing)} windows have no DistilBERT probabilities: run the notebook again")
    thresholds = bert_thresholds()
    print("DistilBERT thresholds (HRAST validation): "
          + ", ".join(f"{READABLE_NAMES[t]} {thresholds[t]:.2f}" for t in TOPICS))
    methods["DistilBERT on Booking blocks"] = bert_table(cleaned_sides[0], cleaned_sides[1], probs, thresholds)
    methods["Fixed rule + DistilBERT (one text)"] = bert_table(cleaned_sides[2], cleaned_sides[3], probs, thresholds)
    PRODUCT["BERT blocks"] = "DistilBERT on Booking blocks"
    PRODUCT["BERT one text"] = "Fixed rule + DistilBERT (one text)"
else:
    pd.DataFrame({"window": all_windows}).to_csv(DATA_FOLDER / "swiss_windows.csv", index=False)
    print(f"DistilBERT: not used. Written data/swiss_windows.csv ({len(all_windows)} windows) for "
          "notebooks/distilbert_swiss_test.ipynb")
    for path in [BERT_PROBS, BERT_VAL_PROBS, HRAST_VAL]:
        if not path.exists():
            print(f"   missing: data/{path.name}")

# ---------- Check 1: topics against the hand labels ----------

def scores(true, pred):
    """Micro precision, recall and F1 over all the cells (reviews x topics)."""
    t, p = true.ravel(), pred.ravel()
    return (precision_score(t, p, zero_division=0), recall_score(t, p, zero_division=0),
            f1_score(t, p, zero_division=0))

print()
print("=== Check 1: topics found by the product against the hand labels (300 reviews x 21 topics) ===")
rows = []
for name, (neg, pos) in methods.items():
    neg_p, neg_r, neg_f1 = scores(true_neg, neg)
    pos_p, pos_r, pos_f1 = scores(true_pos, pos)
    wrong = (neg == 1) & (true_neg == 0)          # topic counted as criticized, but the guest does not criticize it
    rows.append({"method": name,
                 "F1 Neg": neg_f1, "precision Neg": neg_p, "recall Neg": neg_r,
                 "F1 Pos": pos_f1, "precision Pos": pos_p, "recall Pos": pos_r,
                 "criticisms counted": int(neg.sum()), "true criticisms": int(true_neg.sum()),
                 "wrong criticisms": int(wrong.sum()),
                 "of which praise": int((wrong & (true_pos == 1)).sum()),
                 "missed criticisms": int(((neg == 0) & (true_neg == 1)).sum())})
check1 = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)
print(check1.round(3).to_string(index=False))
print("wrong criticisms = topic counted as criticized that the guest does not criticize; "
      "of which praise = the guest actually PRAISES it")

# F1 per topic, for the two ways the product can read the reviews
topic_rows = []
for name in PRODUCT.values():
    neg, pos = methods[name]
    for j, topic in enumerate(TOPICS):
        for side, true, pred in [("Neg", true_neg, neg), ("Pos", true_pos, pos)]:
            topic_rows.append({"method": name, "topic": topic, "side": side,
                               "true": int(true[:, j].sum()), "predicted": int(pred[:, j].sum()),
                               "precision": precision_score(true[:, j], pred[:, j], zero_division=0),
                               "recall": recall_score(true[:, j], pred[:, j], zero_division=0),
                               "F1": f1_score(true[:, j], pred[:, j], zero_division=0)})
topics_table = pd.DataFrame(topic_rows)
for name in [n for n in ["Model 1 on Booking blocks", "DistilBERT on Booking blocks"] if n in methods]:
    show = topics_table[(topics_table["method"] == name) & (topics_table["true"] >= 5)]
    print()
    print(f"F1 per topic, {name} (only topics with at least 5 true labels on that side):")
    print(show.pivot(index="topic", columns="side", values=["true", "predicted", "F1"]).round(2).to_string())
    # Which topics are counted as criticized by mistake most often
    neg, _ = methods[name]
    wrong = (neg == 1) & (true_neg == 0)
    print(f"Wrong criticisms by topic ({name}): "
          + ", ".join(f"{READABLE_NAMES[t]} {int(wrong[:, j].sum())}" for j, t in enumerate(TOPICS)
                      if wrong[:, j].sum() > 0))

# ---------- Check 2: side of each piece (the right answer is the Booking block it comes from) ----------

print()
print("=== Check 2: fixed rule, side of each piece against the Booking blocks ===")
piece_rows = []
for i in np.where(known)[0]:
    for block, right in [(df["liked"].iloc[i], "positive"), (df["disliked"].iloc[i], "negative")]:
        pieces = split_review(block)
        negative, positive, _ = route_pieces(pieces)
        for p in pieces:
            chosen = "negative" if p in negative else ("positive" if p in positive else "aside")
            piece_rows.append({"hotel_id": df["hotel_id"].iloc[i], "review": df["review"].iloc[i],
                               "block": "liked" if right == "positive" else "disliked",
                               "piece": p, "ok": chosen == right})
pieces = pd.DataFrame(piece_rows)
for block in ["liked", "disliked"]:
    part = pieces[pieces["block"] == block]
    print(f"  from '{block}': {len(part)} pieces, right side {part['ok'].mean() * 100:.1f}%")
print(f"  all: {len(pieces)} pieces, right side {pieces['ok'].mean() * 100:.1f}%")
side_by_hotel = pieces.groupby("hotel_id")["ok"].mean()

# ---------- Check 3: predicted mean score of each hotel ----------

weights = pd.read_csv(MODELS_FOLDER / "impact_weights.csv", index_col="topic")["coef"]
with open(MODELS_FOLDER / "impact_intercept.json") as f:
    intercept = json.load(f)["intercept"]
columns = ["Neg_" + t for t in TOPICS] + ["Pos_" + t for t in TOPICS]

def predicted_score(neg, pos):
    """intercept + sum of (share of reviews x weight), ALL 42 weights (as in verify_hotels.py)."""
    shares = pd.DataFrame(np.hstack([neg, pos]), columns=columns).mean()
    return intercept + (shares[weights.index] * weights).sum()

# ---------- Check 4: Fix first and Protect ----------

weights_ok, averages = load_weights()      # reliable weights and average shares, as in report.py

def fix_first(neg):
    """Same rule as make_report in report.py, from a 0/1 table of criticized topics:
    topics at least MIN_GAP above the average hotel, with at least MIN_CRITICS reviews and a reliable
    negative weight, from the most points lost compared with the average hotel."""
    rows = []
    for j, topic in enumerate(TOPICS):
        if topic in EXCLUDED_FROM_FIX_FIRST:
            continue
        n_critics = int(neg[:, j].sum())
        gap = n_critics / len(neg) - averages["Neg_" + topic] / 100
        weight = weights_ok.get("Neg_" + topic)
        if weight is not None and weight < 0 and gap >= MIN_GAP and n_critics >= MIN_CRITICS:
            rows.append((gap * weight, topic))
    return [topic for _, topic in sorted(rows)]

def protect(pos):
    """Same rule as make_report: the N_TOP praised topics with the most points gained."""
    rows = []
    for j, topic in enumerate(TOPICS):
        share = pos[:, j].mean()
        weight = weights_ok.get("Pos_" + topic)
        if weight is not None and weight > 0 and share > 0:
            rows.append((share * weight, topic))
    return [topic for _, topic in sorted(rows, reverse=True)[:N_TOP]]

def names(topics):
    return ", ".join(READABLE_NAMES[t] for t in topics) or "-"

def same_first(a, b):
    """Same n. 1 topic; two empty lists ("no topic clearly worse") also count as the same answer."""
    return (len(a) == 0 and len(b) == 0) or (len(a) > 0 and len(b) > 0 and a[0] == b[0])

hotel_rows = []
for h in hotel_ids:
    m = (df["hotel_id"] == h).to_numpy()
    row = {"hotel_id": h, "hotel": hotel_names[h], "reviews": int(m.sum()),
           "true score": df.loc[m, "score"].mean(),
           "score from labels": predicted_score(true_neg[m], true_pos[m])}
    truth_fix, truth_protect = fix_first(true_neg[m]), protect(true_pos[m])
    row["Fix first (labels)"] = names(truth_fix)
    row["Protect (labels)"] = names(truth_protect)
    for short, name in PRODUCT.items():
        neg, pos = methods[name]
        _, _, f1n = scores(true_neg[m], neg[m])
        _, _, f1p = scores(true_pos[m], pos[m])
        fix, prot = fix_first(neg[m]), protect(pos[m])
        row[f"F1 Neg ({short})"] = f1n
        row[f"F1 Pos ({short})"] = f1p
        row[f"score ({short})"] = predicted_score(neg[m], pos[m])
        row[f"Fix first ({short})"] = names(fix)
        row[f"same n.1 ({short})"] = same_first(truth_fix, fix)
        row[f"Fix first right ({short})"] = f"{len(set(fix) & set(truth_fix))} of {len(fix)}"
        row[f"Protect overlap ({short})"] = f"{len(set(prot) & set(truth_protect))} of {len(truth_protect)}"
    row["right side of pieces"] = side_by_hotel.get(h, np.nan)
    hotel_rows.append(row)
hotels = pd.DataFrame(hotel_rows)

# Safety check: fix_first() must give the same topics as make_report (the real report) on the Booking blocks
for h in hotel_ids:
    m = (df["hotel_id"] == h).to_numpy()
    report = make_report([t for t, k in zip(booking_neg, m) if k], [t for t, k in zip(booking_pos, m) if k])
    if [r["topic"] for r in report["fix_first"]] != fix_first(methods["Model 1 on Booking blocks"][0][m]):
        raise RuntimeError(f"fix_first() and make_report disagree for {h}")

print()
print("=== Check 3: predicted mean score of each hotel (Model 3) ===")
score_columns = ["score from labels"] + [f"score ({short})" for short in PRODUCT]
print(hotels[["hotel", "true score"] + score_columns].round(2).to_string(index=False))
if "BERT blocks" in PRODUCT:
    print("  (Model 3 learned its weights from the topics of Model 1: with DistilBERT the score is only indicative)")
for col in score_columns:
    error = (hotels[col] - hotels["true score"]).abs().mean()
    corr = np.corrcoef(hotels[col], hotels["true score"])[0, 1]
    print(f"  {col:<18} mean error {error:.2f}   correlation with the true score {corr:.2f}")
print(f"  baseline (always {TRAIN_MEAN}) mean error {(hotels['true score'] - TRAIN_MEAN).abs().mean():.2f}")
print("  (only 10 hotels: the correlation is very uncertain)")

print()
print("=== Check 4: Fix first of the product against the same rule applied to the hand labels ===")
for _, r in hotels.iterrows():
    print(f"{r['hotel']}")
    print(f"   {'labels:':<14}Fix first: {r['Fix first (labels)']}   |   Protect: {r['Protect (labels)']}")
    for short in PRODUCT:
        print(f"   {short + ':':<14}Fix first: {r[f'Fix first ({short})']}   (same n.1: {r[f'same n.1 ({short})']}, "
              f"right {r[f'Fix first right ({short})']}; Protect {r[f'Protect overlap ({short})']})")
for short in PRODUCT:
    print(f"Same n.1 as the labels ({short}): {hotels[f'same n.1 ({short})'].sum()} of {len(hotels)} hotels")

# ---------- Save the numbers (no review text: these files can go on GitHub) ----------

RESULTS_FOLDER.mkdir(exist_ok=True)
check1.to_csv(RESULTS_FOLDER / "swiss_test_methods.csv", index=False)
topics_table.to_csv(RESULTS_FOLDER / "swiss_test_topics.csv", index=False)
hotels.to_csv(RESULTS_FOLDER / "swiss_test_hotels.csv", index=False)
print()
print("Saved: results/swiss_test_methods.csv, results/swiss_test_topics.csv, results/swiss_test_hotels.csv")
