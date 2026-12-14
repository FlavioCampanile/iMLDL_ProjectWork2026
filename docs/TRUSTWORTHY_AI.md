# Trustworthy AI

Roomor tells a hotel manager **where to look first**: the topics guests criticise clearly more often than in the
average hotel, ranked by how many rating points a complaint costs, plus the strengths worth protecting. The
manager may spend a renovation budget on what the report says, so the main risk is simple: **money spent on the
wrong thing**. Everything below answers the three questions of the course (limitations, risk and misuse, bias and
data) in the words of the product. The numbers come from `src/check_swiss_test_set.py`, `src/verify_hotels.py` and
`src/verify_full_texts.py`; the full analysis is in `docs/CODE_EXPLANATION.md`.

How the product is built to limit the damage of a wrong answer:

- It says **where to look, not what to do**. Every topic in the report comes with the sentences guests wrote, so
  the manager can read the evidence and catch a wrong ranking before any money is spent.
- Points are shown as **priorities between topics, not as a promise** of a higher score.
- Below **100 reviews** the page and the PDF say that the ranking is only indicative.

## Limitations: where the model fails, and how we know

Measured on **10 Swiss hotels never used to choose anything** (300 Booking.com reviews from 2026, topics labelled
by meaning by us) and on **224 European hotels never seen by Model 3** (82,681 reviews).

| What | Measured | What it means |
|---|---|---|
| It notices a topic more easily than the judgement on it | 205 of the 502 complaints Roomor counted were wrong (41%); 73 of them were praise | "We didn't hear a thing" can be counted as a noise complaint. The topic is found, the verdict is not checked |
| First place to look | Same as our labels in 5 of 10 Swiss hotels (Booking's liked / disliked format); 1 of 10 when each review is one block of text | Read the example sentences before acting; use Booking's format when possible |
| Strengths to protect | 26 of 30 right | Strengths are easier than problems |
| Reviews written as one text (Google, TripAdvisor) | 85% of the pieces end on the right side; same top problem as Booking's own split in 82% of the 224 hotels (41% judging the whole review at once) | The fixed rule works well against Booking's split, less well against labels by meaning |
| Few reviews | With 30 reviews the first place to look agrees with the full picture about half of the time (53%); with 200 reviews, 80% | Hence the 100-review warning |
| Score estimated from the text | Error 0.31 points on the 224 European hotels (always guessing 8.37: 0.52); 0.34 on the Swiss hotels (0.55) | The order between hotels is reliable; the size of the gaps is not: the model squeezes differences (worst case 7.50 predicted for a 6.01 hotel) |
| Association, not cause | Model 3 is a linear regression on review text | Fixing a topic does not guarantee the points it is associated with |
| Topics it does not know | 21 topics only | Air conditioning or a kettle end up under Facilities, Comfort or even Location |
| Language | English only | Reviews in German, French or Italian are skipped **without a warning** (not fixed yet) |

What we tried and did not keep: fine-tuned DistilBERT finds topics better on HRAST (F1 0.890 against 0.857, three
seeds), but on the Swiss hotels it counted 209 wrong complaints instead of 205 and gave the same first place in 4
of 10 hotels instead of 5. It is 268 MB and slow without a GPU, so it stays an experiment
(`experiments/compare_distilbert.py`).

## Risk and misuse: how it could cause harm, and to whom

- **The hotel:** a renovation budget spent on the wrong topic. Answered with the evidence under every topic, the
  100-review warning and the wording "priorities, not promises". The report never says what to renovate.
- **Employees:** reviews name people ("the receptionists Pia was just exceptional"). A manager could turn complaints filed
  under Staff against one person. Names are **not hidden yet**; this is a known gap, not a solved one.
- **Guests:** the demo keeps a log of every request (`app/requests_log.csv`, not on GitHub) with numbers only: time,
  type of input, number of reviews, first topic. Review texts are never saved.
- **Gaming:** a manager could paste only some reviews to get a nicer report. Roomor cannot detect this; it reads
  only what it is given.

## Bias and data: where the data is from, and what is missing

| Data | Used for | What is missing or skewed |
|---|---|---|
| HRAST, 23,105 hotel review sentences after duplicates (Kaggle, CC BY-NC 4.0) | Models 1 and 2 | Non-commercial licence: a real product would need its own labels. Sentences come from 42 hotels in a few cities |
| 515K Hotel Reviews Data in Europe, Booking.com 2015–2017 (Kaggle, CC0) | Model 3 and the average hotel | Six big cities (London, Paris, Barcelona, Amsterdam, Vienna, Milan), English only, almost half of the reviewers British. No mountain resorts, no reviews after 2017 |
| Swiss test set, 10 hotels × 30 reviews, 2026, copied by hand | Final test of the whole product | Small. Topics pre-filled by Claude and reviewed one by one by us; no second independent labelling, so no measure of agreement between labellers |

The Swiss test set was built with **fewer city hotels on purpose** (three hotels in Zermatt, one in Lugano) to
test data unlike the training data: the score error is 0.34, close to 0.31 on big-city hotels, but in Zermatt,
where guests complain little, Roomor squeezes high scores towards the average (9.63 read as 8.82).

We did not scrape any website. The Swiss reviews contain real guest text and are not published.

## Built with AI tools

- **Claude Code wrote the code**, step by step from our prompts, with a line-by-line explanation
  (`docs/CODE_EXPLANATION.md`) and numbers to check each result. Neither of us is a programmer; the course allows
  AI tools.
- **Claude pre-filled the Swiss topic labels** (300 reviews × 21 topics). It read only the review text, not
  Booking's fields or the model's output, and we reviewed every label.
- **What stayed ours:** the method choices, each with a reason. DistilBERT left out of the product; no relabelling
  after seeing the results; the Swiss reviews never used to choose anything (no threshold or rule tuned on the
  Swiss test hotels).
