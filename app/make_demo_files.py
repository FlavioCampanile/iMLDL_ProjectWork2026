import sys
from pathlib import Path
import pandas as pd

# Writes the files for the live demo into app/demo_files/ (not on GitHub: they contain real reviews):
#   Royal_Luzern_Booking_reviews.csv   30 Booking.com reviews of Hotel Royal Luzern (liked / disliked;
#                                      the one review copied as one text goes in the "text" column)
#   citizenM_Zurich_Google_reviews.csv 30 Google reviews of citizenM Zurich, each one text
# Input:  data/swiss_test_set_booking.csv and data/google_check.xlsx (kept by the team, not on GitHub)
# Use:    python app/make_demo_files.py

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "demo_files"
OUT.mkdir(exist_ok=True)

swiss = pd.read_csv(ROOT / "data" / "swiss_test_set_booking.csv", encoding="utf-8-sig", keep_default_na=False)
luzern = swiss[swiss["hotel_id"] == "H033"]
booking = pd.DataFrame({"hotel_name": luzern["hotel_name"], "score": luzern["score"],
                        "liked": luzern["liked"], "disliked": luzern["disliked"], "text": luzern["text_if_unknown"]})
booking.to_csv(OUT / "Royal_Luzern_Booking_reviews.csv", index=False, encoding="utf-8-sig")

google = pd.read_excel(ROOT / "data" / "google_check.xlsx")
google.insert(0, "hotel_name", "citizenM Zürich")
google[["hotel_name", "score", "text"]].to_csv(OUT / "citizenM_Zurich_Google_reviews.csv", index=False,
                                               encoding="utf-8-sig")
print(f"Written to {OUT}: {len(booking)} Booking reviews, {len(google)} Google reviews")
sys.exit(0)
