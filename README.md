# Roomor

> *Your guests talk. We translate.*

Roomor reads a hotel's guest reviews and tells the manager **what to fix first**, ranking topics by how many rating points they cost (and which strengths to protect).

**Course:** 7,230 | 8,230 - Introduction to Machine Learning and Deep Learning (Autumn Semester 2026)  
**Institution:** University of St. Gallen (HSG)  
**Founders (Team 1):** Flavio Massimo Campanile & Filippo Strafile  
**Instructor:** Prof. Dr. Bruno Rodrigues

---

## Repository structure

```
iMLDL_ProjectWork2026/
├── README.md              this file
├── requirements.txt       Python libraries and versions
├── src/                   final pipeline (the code that builds the product)
│   ├── topic_model.py       Model 1 · topics (21 logistic regressions on TF-IDF)
│   ├── sentiment_model.py   Model 2 · sentiment (logistic regression on TF-IDF)
│   ├── pipeline.py          shared functions to read a review (imported, not run)
│   ├── apply_topics.py      applies Model 1 to the 515K Booking.com reviews
│   ├── impact_full.py       Model 3 · impact on the rating (linear regression + bootstrap by hotel)
│   ├── report.py            report "what to fix first" for one hotel
│   ├── pdf_report.py        the report for the hotel management as a PDF (10 Swiss hotels)
│   ├── verify_hotels.py     predicted vs true score of the 224 test hotels
│   ├── check_swiss_test_set.py  test of the whole product on 10 Swiss hotels (300 Booking reviews with hand labels)
│   ├── verify_full_texts.py     test of the fixed rule: Booking's liked / disliked glued into one text, 224 test hotels
│   ├── check_booking_hotel.py   the same test on one real hotel, with real punctuation
│   ├── check_pieces.py          prepares the manual check of the fixed rule (data/manual_check.xlsx)
│   ├── explain_hotel.py         what Model 3 says about one hotel, review by review
│   └── export_split.py      saves the train / validation / test sentences of Model 1 (for DistilBERT)
├── experiments/           earlier versions and sensitivity analyses (not part of the final pipeline)
│   ├── impact_model.py      first Model 3 on the 300-review sample (mid-term)
│   ├── impact_nothing.py    sensitivity analysis of the "nothing" rule
│   ├── compare_distilbert.py  Model 1 (TF-IDF) vs DistilBERT on the same test sentences
│   └── choose_thresholds.py   choice of the fixed rule's thresholds (0.50 / 0.50), on train hotels only
├── notebooks/             Google Colab notebooks: DistilBERT on the 21 topics (training, GPU needed) and on the Swiss test set
├── results/               charts and numbers produced by the scripts (the PDF reports in results/reports/ are not on GitHub: they quote real reviews)
├── app/                   live demo (Streamlit): a hotel's reviews in, the report out (see app/README.md)
├── website/               the Roomor website (one page: index.html, styles.css, script.js)
├── docs/
│   ├── CODE_EXPLANATION.md  line-by-line guide to the code
│   └── TRUSTWORTHY_AI.md    limitations, risk and misuse, bias and data, use of AI tools
├── data/                  datasets – only the team's hotel catalogue is on GitHub (see data/README.md)
└── models/                trained models (Model 1, 2 and 3) – on GitHub (see models/README.md)
```

## Pipeline

| Step | Piece | What it does | Script |
|---|---|---|---|
| 1 | Model 1 · topics | Which of 21 topics a piece of a review mentions | `src/topic_model.py` |
| 2 | Model 2 · sentiment | Positive or negative, with a probability | `src/sentiment_model.py` |
| 3 | Topic table | Applies Model 1 to the 515K reviews: one 0/1 row per review | `src/apply_topics.py` |
| 4 | Model 3 · impact | Rating points lost or gained per topic | `src/impact_full.py` |
| 5 | Report | Ranks what to fix first and what to protect, for one hotel | `src/report.py` |
| 6 | PDF report | The report for the management: summary, where to look first (table + chart), what guests say, what to protect, how to read it | `src/pdf_report.py` |

## Try the live demo

The demo needs only the trained models in `models/`, no dataset:

```
pip install -r requirements.txt
streamlit run app/app.py
```

The browser opens at http://localhost:8501. Upload a CSV or Excel file with the reviews of one hotel (Booking.com columns `liked` / `disliked`, or one column `text` for Google and TripAdvisor reviews; a template can be downloaded from the page) or paste the reviews, one per block. The page shows where to look first, what to protect, the sentences behind each topic, and a PDF report to download. Details in [`app/README.md`](app/README.md).

## How to reproduce the results

The trained models are already in `models/`: to produce a report you do not need to retrain anything, only to download the 515K dataset (step 2). The Kaggle datasets are not on GitHub (licenses and file size), nor are the files with reviews copied by hand (see `data/README.md`). Running the scripts below recreates the models and every number from scratch.

**1. Install the libraries** (results obtained with Python 3.12):

```
pip install -r requirements.txt
```

**2. Download the two datasets from Kaggle and put them in `data/`** (lowercase: on Mac and Linux `Data` would be a different folder):

- [HRAST](https://www.kaggle.com/datasets/costastziouvas/hotel-reviews-aspects-sentiments-and-topics) → `data/HRAST.csv`
- [515K Hotel Reviews Data in Europe](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe) → `data/Hotel_Reviews.csv` (238 MB)

**3. Run the scripts in this order** (the commands are written for the repository root folder; the scripts find `data/` and `models/` by themselves):

| # | Command | Reads | Creates |
|---|---|---|---|
| 1 | `python src/topic_model.py` | `data/HRAST.csv` | `models/topic_model.joblib` |
| 2 | `python src/sentiment_model.py` | `data/HRAST.csv` | `models/sentiment_model.joblib` |
| 3 | `python src/apply_topics.py` | `data/Hotel_Reviews.csv` and the two `.joblib` files | `data/review_topics.csv` |
| 4 | `python src/impact_full.py` | `data/review_topics.csv` | `models/impact_weights.csv`, `models/impact_intercept.json` |
| 5 | `python src/report.py` | `data/Hotel_Reviews.csv`, `models/` | prints the report of 3 hotels never seen by Model 3 |
| 6 | `python src/verify_hotels.py` | `data/review_topics.csv`, `models/impact_weights.csv`, `models/impact_intercept.json` | `results/hotel_scores.png` (predicted vs true score of the 224 test hotels) |
| 7 | `python src/export_split.py` | `data/HRAST.csv` | `data/hrast_train.csv`, `data/hrast_val.csv`, `data/hrast_test.csv` (same split as script 1, for the DistilBERT experiment) |

`src/pipeline.py` contains the functions shared by the scripts (cleaning, windows, topics): it is imported and must not be run.

Scripts 1 and 2 can be swapped; 3 needs both of them, 4 needs the output of 3, 5 needs 1, 2 and 4, and 6 needs 3 and 4. 7 is independent of the others. On our computer script 3 took about 4 minutes and script 4 about 8-9 minutes (the bootstrap).

**Swiss test set (needs the files with reviews copied by hand, not on GitHub):** `python src/check_swiss_test_set.py` reads `data/swiss_test_set_booking.csv` and `data/swiss_test_labels.xlsx` and compares the product with the hand labels on 10 Swiss hotels (topics, fixed rule, predicted score, Fix first / Protect); it saves the numbers in `results/swiss_test_*.csv`. To add DistilBERT: run `python src/export_split.py`, run `notebooks/distilbert_swiss_test.ipynb` on Google Colab with the file `data/swiss_windows.csv` written by the first run, put `distilbert8_swiss_probs.csv` and `distilbert8_val_probs.csv` in `data/` and run the script again.

**PDF reports for the hotel management (Swiss test set):** `python src/pdf_report.py` reads `data/swiss_test_set_booking.csv` (and, if the hotel is there, city and stars from `data/Hotel_Database.xlsx`) and writes one 2-page PDF per hotel in `results/reports/` (e.g. `H001_citizenM_Zurich.pdf`): a short summary, where to look first (table and chart against the average hotel), pieces of real reviews as evidence, what to protect and how to read the report. It uses the trained models in `models/` and shows the same numbers as `src/report.py`; it needs `reportlab` (in `requirements.txt`). The PDFs are not on GitHub, because they quote real reviews.

**Optional (sensitivity analysis):** set `USE_NOTHING_RULE = True` in `src/apply_topics.py`, run it again (it creates `data/review_topics_nothing.csv` and does not touch the original table), run `python experiments/impact_nothing.py`, then put the rule back to `False`.

**Optional (mid-term version of Model 3):** `python experiments/impact_model.py` reads `data/WWRSF_HotelReviewRegression.xlsx` (300-review sample).

## Datasets

| Dataset | Source | License | Used for |
|---|---|---|---|
| HRAST (23,113 review sentences, 21 topic labels + sentiment) | [Kaggle](https://www.kaggle.com/datasets/costastziouvas/hotel-reviews-aspects-sentiments-and-topics) | CC BY-NC 4.0 | Model 1 and Model 2 |
| 515K Hotel Reviews Data in Europe (Booking.com) | [Kaggle](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe), by Jiashen Liu | CC0 | Model 3 |

We did not scrape any data ourselves (Booking.com terms, section A15.2). According to its Kaggle page, the 515K dataset was scraped from Booking.com by its author, and the data is originally owned by Booking.com.

### HRAST: attribution and citation

"Hotel Reviews: Aspects, Sentiments and Topics (HRAST)", published on [Kaggle](https://www.kaggle.com/datasets/costastziouvas/hotel-reviews-aspects-sentiments-and-topics) by Costas Tziouvas under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (attribution required, non-commercial use only). Changes we made: one empty column and 8 duplicate sentences are removed when the data is loaded for Model 1; Model 2 uses only part of the sentences. The dataset page lists these citations:

- Andreou, C., Tsapatsoulis, N., & Anastasopoulou, V. (2023). A Dataset of Hotel Reviews for Aspect-Based Sentiment Analysis and Topic Modeling. In *2023 18th International Workshop on Semantic and Social Media Adaptation & Personalization (SMAP 2023)* (pp. 1-9). IEEE. https://doi.org/10.1109/SMAP59435.2023.10255219
- Tsapatsoulis, N., Voutsa, M. C., & Djouvas, C. (2025). Biased by Design? Evaluating LLM Annotation Performance for Real-World and Synthetic Hotel Reviews. *AI*, forthcoming (as listed on the dataset page).

## Trustworthy AI

See [`docs/TRUSTWORTHY_AI.md`](docs/TRUSTWORTHY_AI.md).
