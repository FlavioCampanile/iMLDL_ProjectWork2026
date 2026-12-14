# app/

Live demo of Roomor: a hotel's reviews go in, "where to look first" and "what to protect" come out, with the
evidence (pieces of real reviews) and a PDF report to download. Everything is computed by the saved models in
`models/` through the same functions as the report (`src/report.py`, `src/pdf_report.py`): nothing is retrained.

## Run it

From the main folder of the repository:

```
pip install -r requirements.txt
streamlit run app/app.py
```

The browser opens at http://localhost:8501. No internet connection is needed: the models are on the computer.

## Three ways to give the reviews

| Input | Reviews | How Roomor reads them |
|---|---|---|
| **Upload a file** (CSV or Excel) | Booking.com: columns `liked` and `disliked` | the guest already split praise and criticism: Model 1 (topics) and Model 3 (score points) |
| | Google, TripAdvisor: column `text` | the fixed rule cuts each review into pieces, Model 2 (sentiment) decides praise or criticism, then Models 1 and 3 |
| **Paste reviews** | one review per block, an empty line between reviews | as the `text` column |
| **Example hotels** | the 10 hotels of the Swiss test set | only if `data/swiss_test_set_booking.csv` is on the computer (not on GitHub) |

A file can mix the two kinds; `score` and `hotel_name` are optional. Other accepted column names are in
`COLUMNS` in `reviews_input.py`. For reviews written as one text, the page shows how each review was cut
and read (underlined: criticism solid, praise dotted, with the topics found).

## Files

- `app.py`: the page (Streamlit).
- `reviews_input.py`: reads the file or the pasted text and turns it into the negative and positive text of each review.
- `make_demo_files.py`: writes `demo_files/` for the presentation (30 Booking reviews of Hotel Royal Luzern,
  30 Google reviews of citizenM Zürich) from the team's data files. **Not on GitHub**: they contain real reviews.
- `requests_log.csv`: one line per request (time, input, number of reviews, Fix first). Numbers only, never
  review texts. **Not on GitHub.**
- The colors of the page are in `.streamlit/config.toml` (main folder).
