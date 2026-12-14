import io
import re
import unicodedata
from datetime import date
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                  # draw the chart into a file, without opening a window
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                KeepTogether)
from pipeline import ROOT, DATA_FOLDER, TOPICS, clean_negative, topics_of_many_texts, split_full_text
from report import (make_report, load_weights, READABLE_NAMES, EXCLUDED_FROM_FIX_FIRST,
                    MIN_GAP, MIN_CRITICS, N_TOP)

# The report for the hotel management, as a PDF: one file per hotel.
# It shows the same numbers as make_report in report.py (nothing is computed in a different way),
# written for a hotel manager: a short summary, "where to look first" with a chart, what guests
# actually wrote, what to protect, and how to read the report (with its limits).
# Use:    python src/pdf_report.py
#         -> results/reports/<hotel id>_<hotel name>.pdf for the 10 hotels of the Swiss test set
# Input:  data/swiss_test_set_booking.csv (Booking reviews); data/Hotel_Database.xlsx only to add city,
#         stars and cluster under the title: a hotel that is not in the catalogue gets its report anyway
# Note:   the PDFs quote pieces of real reviews: like the reviews, they are not on GitHub.

REPORTS_FOLDER = ROOT / "results" / "reports"
RECOMMENDED_REVIEWS = 100   # below this the report says that the ranking is only indicative (context, 23 Nov:
                            # with 30 reviews the n. 1 topic matches the full report in 53% of cases)
CHART_TOPICS = 8            # how many topics the chart shows (8: the chart fits on page 1)

# Colors: Roomor brown and cream for text and boxes; for the chart a more saturated brown (the hotel)
# and a neutral gray (the average hotel), checked with the dataviz palette validator
BROWN = colors.HexColor("#7a5c46")
CREAM = colors.HexColor("#f6f2ec")
INK = colors.HexColor("#2b2420")
MUTED = colors.HexColor("#6b625b")
LINE = colors.HexColor("#d9d1c7")
HOTEL_COLOR = "#a0522d"
AVERAGE_COLOR = "#8f969c"

# ---------- Text styles (built-in Helvetica: works on every computer) ----------

def style(name, size, leading=None, color=INK, bold=False, space_after=0, space_before=0, keep_with_next=0):
    return ParagraphStyle(name, fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size,
                          leading=leading or size * 1.3, textColor=color,
                          spaceAfter=space_after, spaceBefore=space_before, keepWithNext=keep_with_next)

S_BRAND = style("brand", 10, color=BROWN, bold=True)
S_TITLE = style("title", 20, leading=24, bold=True, space_after=2)
S_SUB = style("sub", 9.5, color=MUTED, space_after=8)
S_H1 = style("h1", 13, leading=16, color=BROWN, bold=True, space_before=10, space_after=4, keep_with_next=1)
S_H2 = style("h2", 10.5, bold=True, space_before=6, space_after=2)
S_BODY = style("body", 9.5, leading=13.5, space_after=4)
S_INTRO = style("intro", 9.5, leading=13.5, space_after=4, keep_with_next=1)   # a title and its intro never split
S_SMALL = style("small", 8, leading=10.5, color=MUTED)
S_QUOTE = style("quote", 9, leading=12.5, color=INK)
S_CELL = style("cell", 8.5, leading=11)
S_CELL_B = style("cellb", 8.5, leading=11, bold=True)
S_TILE_NUM = style("tilenum", 18, leading=21, bold=True, color=BROWN)
S_TILE_LAB = style("tilelab", 8, leading=10, color=MUTED)

def p(text, st=S_BODY):
    """A paragraph. Texts that come from data (hotel names, reviews) must be escaped first with esc()."""
    return Paragraph(text, st)

def esc(text):
    """Escape the characters that have a meaning in the paragraph markup (&, <, >)."""
    return escape(str(text))

def pct(x):
    return f"{x * 100:.0f}%"

# ---------- Numbers for one hotel ----------

def hotel_texts(reviews):
    """Negative and positive text of each review, as in src/check_swiss_test_set.py: the Booking blocks
    (disliked / liked); the reviews copied as one text go through the fixed rule + Model 2."""
    negative, positive = [], []
    for _, r in reviews.iterrows():
        if r["fields_known"] == "yes":
            negative.append(r["disliked"])
            positive.append(r["liked"])
        else:
            neg, pos, _, _ = split_full_text(r["text_if_unknown"])
            negative.append(neg)
            positive.append(pos)
    return negative, positive

def criticism_table(negative_texts):
    """For every topic that can enter Fix first (reliable negative weight, not excluded): share of reviews
    that criticize it in this hotel and in the average hotel. Same counts as make_report."""
    weights, averages = load_weights()
    found = topics_of_many_texts([clean_negative(t) for t in negative_texts])
    rows = []
    for topic in TOPICS:
        weight = weights.get("Neg_" + topic)
        if topic in EXCLUDED_FROM_FIX_FIRST or weight is None or weight >= 0:
            continue
        n_critics = sum(1 for f in found if topic in f)
        rows.append({"topic": topic, "name": READABLE_NAMES[topic], "n_critics": n_critics,
                     "share": n_critics / len(negative_texts), "average": averages["Neg_" + topic] / 100})
    return pd.DataFrame(rows)

# ---------- The chart ----------

def criticism_figure(table, fix_topics):
    """Dot plot: for each topic, share of reviews that criticize it in this hotel (colored dot, value written
    next to it) and in the average hotel (gray tick). Topics in Fix first are written in bold.
    Returns the matplotlib figure (also used by the live demo in app/)."""
    # The topics to show: all the Fix first topics, then the most criticized ones, up to CHART_TOPICS
    table = table.copy()
    table["in_fix"] = table["topic"].isin(fix_topics)
    table = table.sort_values(["in_fix", "share", "average"], ascending=[False, False, False]).head(CHART_TOPICS)
    table = table.sort_values("share")                       # the most criticized at the top of the chart

    fig, ax = plt.subplots(figsize=(6.8, 0.3 * len(table) + 0.95), dpi=200, facecolor="white")
    y = np.arange(len(table))
    for yi, (_, r) in zip(y, table.iterrows()):
        ax.plot([r["average"] * 100, r["share"] * 100], [yi, yi], color="#d9d1c7", linewidth=2, zorder=1)
    ax.scatter(table["average"] * 100, y, marker="|", s=220, linewidths=2.2, color=AVERAGE_COLOR,
               zorder=2, label="Average hotel")
    ax.scatter(table["share"] * 100, y, s=70, color=HOTEL_COLOR, edgecolors="white", linewidths=1.5,
               zorder=3, label="This hotel")
    for yi, (_, r) in zip(y, table.iterrows()):
        # The value of this hotel next to its dot, on the side away from the gray tick
        if r["share"] >= r["average"]:
            ax.text(r["share"] * 100 + 1.2, yi, f"{r['share'] * 100:.0f}%", va="center", ha="left",
                    fontsize=8, color="#2b2420")
        else:
            ax.text(r["share"] * 100 - 1.2, yi, f"{r['share'] * 100:.0f}%", va="center", ha="right",
                    fontsize=8, color="#2b2420")
    ax.set_yticks(y)
    ax.set_yticklabels(table["name"], fontsize=8.5, color="#2b2420")
    for label, in_fix in zip(ax.get_yticklabels(), table["in_fix"]):
        if in_fix:
            label.set_fontweight("bold")
    right = max(table["share"].max(), table["average"].max()) * 100
    ax.set_xlim(-5, max(10, right * 1.15 + 4))           # -5: room for a label left of a dot at 0%
    ax.set_xticks([t for t in ax.get_xticks() if t >= 0])
    ax.set_xlim(-5, max(10, right * 1.15 + 4))
    ax.set_xlabel("Share of reviews that criticize the topic (%)", fontsize=8, color="#6b625b")
    ax.tick_params(axis="x", labelsize=7.5, colors="#6b625b")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#ece6df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#d9d1c7")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7.5, frameon=False, ncol=2,
              handletextpad=0.4, borderaxespad=0.2)
    fig.tight_layout()
    return fig

def criticism_chart(table, fix_topics):
    """The chart of criticism_figure as a PNG image in memory, for the PDF."""
    fig = criticism_figure(table, fix_topics)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200)
    plt.close(fig)
    buffer.seek(0)
    width = 165 * mm
    return Image(buffer, width=width, height=width * fig.get_figheight() / fig.get_figwidth())

# ---------- Building blocks of the page ----------

def stat_tiles(items):
    """A row of boxes with a big number and a label under it."""
    cells = [[p(value, S_TILE_NUM), p(label, S_TILE_LAB)] for value, label in items]
    table = Table([cells], colWidths=[170 * mm / len(items)] * len(items))
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CREAM),
        ("LINEAFTER", (0, 0), (-2, -1), 2, colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return table

def strength_tile(protect):
    """The name of the first strength for its box: smaller letters if the name is long."""
    if not protect:
        return "-"
    name = esc(protect[0]["name"])
    return name if len(name) <= 12 else f"<font size=11>{name}</font>"

def data_table(header, rows, widths):
    """A simple table: header in bold on cream, thin lines between the rows."""
    data = [[p(h, S_CELL_B) for h in header]] + [[p(c, S_CELL) for c in row] for row in rows]
    table = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), CREAM),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table

def note_box(text):
    """A cream box with a short note (used for the summary)."""
    table = Table([[p(text, S_BODY)]], colWidths=[170 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CREAM), ("LINEBEFORE", (0, 0), (0, -1), 3, BROWN),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table

def quotes(examples):
    """The pieces of real reviews shown as evidence (windows of up to 12 words, without punctuation)."""
    return [p(f"&ldquo;&hellip;{esc(e)}&hellip;&rdquo;", S_QUOTE) for e in examples]

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 12 * mm, "Roomor  ·  Your guests talk. We translate.")
    canvas.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()

# ---------- The report of one hotel ----------

def build_pdf(path, hotel_name, details, negative_texts, positive_texts, average_score=None,
              source="Booking.com reviews"):
    """Write the PDF report of one hotel and return the report of make_report (to check the numbers).
    hotel_name, details: title and line under it (e.g. "Zurich · 4-star · Urban/Business"; "" = no line);
    negative_texts, positive_texts: one negative and one positive text per review, as for make_report;
    average_score: the average guest score, if known (None: the box shows "-")."""
    report = make_report(negative_texts, positive_texts)
    crit = criticism_table(negative_texts)
    fix, protect = report["fix_first"], report["protect"]
    n = report["n_reviews"]
    # Safety check: the chart and the table must show the same numbers
    for r in fix:
        assert abs(crit.set_index("topic").loc[r["topic"], "share"] - r["share"]) < 1e-9
    story = []

    # --- Header and summary ---
    story.append(p("ROOMOR", S_BRAND))
    story.append(p(esc(hotel_name), S_TITLE))
    today = date.today()
    first_line = f"{esc(details)}<br/>" if details else ""        # no line if city and stars are unknown
    story.append(p(f"{first_line}"
                   f"Guest review report · {n} {esc(source)} · {today.day} {today:%B %Y}", S_SUB))
    score = "-" if average_score is None else f"{average_score:.1f}<font size=10> / 10</font>"
    story.append(stat_tiles([
        (score, "Average guest score"),
        (str(n), "Reviews read"),
        (str(len(fix)) if fix else "0", "Topics to look at first"),
        (strength_tile(protect), "Strongest asset"),
    ]))
    story.append(Spacer(1, 8))

    summary = []
    if fix:
        first = fix[0]
        summary.append(f"<b>Look first at {esc(first['name'])}.</b> {pct(first['share'])} of reviews criticize it, "
                       f"against {pct(first['average'])} in the average hotel.")
        if len(fix) > 1:
            others = ", ".join(esc(r["name"]) for r in fix[1:3])
            summary.append(f"Also clearly above the average hotel: {others}.")
    else:
        summary.append("<b>No topic is criticized clearly more than in the average hotel.</b> "
                       "There is no urgent area to fix in these reviews.")
    if protect:
        summary.append(f"<b>Protect {esc(protect[0]['name'])}:</b> praised in {pct(protect[0]['share'])} of reviews, "
                       "it is the strength worth the most score points.")
    if n < RECOMMENDED_REVIEWS:
        summary.append(f"<font color='#6b625b'>Based on {n} reviews: the ranking is indicative. "
                       f"We recommend at least {RECOMMENDED_REVIEWS} reviews from the last 12-18 months.</font>")
    story.append(note_box("<br/>".join(summary)))

    # --- 1. Where to look first ---
    story.append(p("1. Where to look first", S_H1))
    story.append(p("A topic enters this list only if guests criticize it clearly more often than in the average "
                   f"hotel (at least {MIN_GAP * 100:.0f} percentage points more, and at least {MIN_CRITICS} reviews). "
                   "Topics are ordered by how much they lower the score compared with the average hotel.", S_INTRO))
    if fix:
        rows = []
        for i, r in enumerate(fix, start=1):
            check = " <font color='#7a5c46'><i>check the examples</i></font>" if r["check"] else ""
            rows.append([f"<b>{i}. {esc(r['name'])}</b>", f"{r['n_critics']} ({pct(r['share'])})",
                         pct(r["average"]), f"{r['extra_points']:+.2f}",
                         f"{r['n_negative']} of {r['n_critics']}{check}"])
        story.append(data_table(["Topic", "Reviews that criticize it", "Average hotel",
                                 "Score points vs average", "Clearly negative"],
                                rows, [42, 34, 26, 34, 34]))
        story.append(Spacer(1, 3))
        story.append(p("<i>Score points vs average</i>: how much the criticisms of this topic lower the average score "
                       "compared with an average hotel; use it to compare topics, not as a forecast. "
                       "<i>Clearly negative</i>: in how many of these reviews the sentence about the topic also "
                       "sounds negative to our sentiment model.", S_SMALL))
    else:
        story.append(note_box("No topic is clearly worse than in the average hotel."))
    story.append(Spacer(1, 6))
    story.append(KeepTogether([
        p("How often each topic is criticized: this hotel and the average hotel", S_H2),
        criticism_chart(crit, [r["topic"] for r in fix]),
        p("Average hotel: the 1,269 hotels (432,531 Booking.com reviews) Roomor learned from. "
          f"Topics in bold are in the list above; the others are less than {MIN_GAP * 100:.0f} points above "
          f"the average hotel, or fewer than {MIN_CRITICS} reviews criticize them.", S_SMALL),
    ]))

    # --- 2. What guests say ---
    title = [p("2. What guests say", S_H1),
             p("Pieces of real reviews behind each topic (the most negative ones for the topics to look at, "
               "the most positive ones for the strengths; 12 words at most, punctuation removed). "
               "Read them before deciding: they are the evidence."
               + (f" Examples are shown for the first {N_TOP} topics." if len(fix) > N_TOP else ""), S_INTRO)]
    shown = [r for r in fix if r["examples"]]
    if shown:
        for i, r in enumerate(shown):
            block = [p(f"To look at: {esc(r['name'])}", S_H2)] + quotes(r["examples"])
            # the title of the section stays on the same page as its first block of examples
            story.append(KeepTogether(title + block if i == 0 else block))
    else:
        story.extend(title)
        story.append(p("No topic to look at first in this hotel: the examples of the strengths are in section 3.",
                       S_BODY))

    # --- 3. What to protect ---
    story.append(p("3. What to protect", S_H1))
    story.append(p("The strengths that add the most score points: share of reviews that praise them times the "
                   "points a praise is worth on average.", S_INTRO))
    if protect:
        story.append(data_table(["Strength", "Reviews that praise it", "Score points"],
                                [[f"<b>{esc(r['name'])}</b>", pct(r["share"]), f"{r['points']:+.2f}"]
                                 for r in protect], [60, 55, 55]))
        for r in protect:
            if r["examples"]:
                story.append(KeepTogether([p(f"Strength: {esc(r['name'])}", S_H2)] + quotes(r["examples"])))

    # --- 4. How to read this report ---
    story.append(p("4. How to read this report", S_H1))
    limits = [
        "<b>A list of where to look first, with the evidence; not an order.</b> Read the examples and check "
        "the topic on site before spending money.",
        "<b>Association, not cause.</b> Guests who criticize a topic give lower scores on average; fixing it "
        "does not guarantee a higher score.",
        "<b>Roomor counts the topic, not always the judgment.</b> Praise written in the \"disliked\" field "
        "(\"the receptionist was exceptional\") can be counted as a criticism. The column <i>Clearly negative</i> "
        "and the examples help to spot it. On 10 Swiss hotels checked by hand, the n. 1 topic to look at "
        "matched our reading in 5 hotels; the strengths matched in 26 of 30 cases.",
        "<b>Score points are relative priorities.</b> They compare topics with each other; they are not "
        "points that can be won back one by one.",
        f"<b>Enough reviews.</b> With fewer than {RECOMMENDED_REVIEWS} reviews the ranking can change with "
        "a few reviews more or less. Only English reviews are read.",
    ]
    for text in limits:
        story.append(p("•&nbsp;&nbsp;" + text, S_BODY))
    story.append(Spacer(1, 4))
    story.append(p("How it works: three machine learning models trained once on public data (HRAST, about 23,000 hotel "
                   "review sentences; 515,738 Booking.com reviews) find the topics of each review, whether they are "
                   "praised or criticized, and how many score points each topic is worth. The models are never "
                   "retrained for a hotel: its reviews only go through them.", S_SMALL))

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=16 * mm, bottomMargin=20 * mm,
                            title=f"Roomor report - {hotel_name}", author="Roomor")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return report

# ---------- The 10 hotels of the Swiss test set (only with "python src/pdf_report.py") ----------

if __name__ == "__main__":
    reviews = pd.read_csv(DATA_FOLDER / "swiss_test_set_booking.csv", encoding="utf-8-sig", keep_default_na=False)
    catalogue = pd.read_excel(DATA_FOLDER / "Hotel_Database.xlsx").set_index("ID_Hotel")
    catalogue = catalogue[~catalogue.index.duplicated()]
    REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)
    for hotel_id in dict.fromkeys(reviews["hotel_id"]):             # the hotels in the order of the file
        hotel_reviews = reviews[reviews["hotel_id"] == hotel_id]
        hotel_name = hotel_reviews["hotel_name"].iloc[0]          # the name written in the reviews file
        if hotel_id in catalogue.index:                           # city, stars and cluster, if we know them
            info = catalogue.loc[hotel_id]
            details = f"{info['City']} · {int(info['Stars (Booking)'])}-star · {info['Cluster']}"
        else:
            details = ""                                          # the report is made anyway
        # File name: only letters, digits and "_" (accents and "&" removed, so it opens on every computer)
        plain = unicodedata.normalize("NFKD", hotel_name.replace("&", " and "))   # "ü" -> "u" + accent
        name = re.sub(r"[^A-Za-z0-9]+", "_", plain.encode("ascii", "ignore").decode()).strip("_")
        path = REPORTS_FOLDER / f"{hotel_id}_{name}.pdf"
        negative, positive = hotel_texts(hotel_reviews)
        report = build_pdf(path, hotel_name, details, negative, positive,
                           average_score=hotel_reviews["score"].astype(float).mean())
        fix = ", ".join(r["name"] for r in report["fix_first"]) or "-"
        print(f"{hotel_id} {hotel_name:<32} Fix first: {fix:<55} -> results/reports/{path.name}")
