Uber NCR Ride Cancellation Analysis
Exploratory analysis and leakage-free classification on 150,000 NCR Uber
ride bookings (21 columns). Originally built during a one-month AIML
internship at Design Pods (June 2026); this is the clean rerun.
The honest headline
**At booking time, this dataset contains almost no signal about whether
a booking will complete.** Using only booking-time features, all three
models score ROC-AUC ≈ 0.50 (guessing) on a held-out test set.
An earlier version of this notebook reported near-100% scores. Those
were wrong: the model was fed post-outcome columns (cancellation/
incomplete fields, ratings, booking value, payment method, VTAT/CTAT)
that only exist after the outcome is known. That is target leakage.
This rerun removes them, and the scores below are the ones to quote.
Dataset
Kaggle: Uber Ride Analytics Dashboard
  (ncr_ride_bookings.csv, 150,000 rows × 21 columns)
Download it from Kaggle and place the CSV in this folder. It is not
  committed here.
This is a public Kaggle dataset, not official Uber data. The very
  flat cancellation rates across hour, weekday, month and vehicle type
  (see below) suggest it may be simulated, so findings describe this
  dataset, not real Uber operations.
What happened in the data
Booking status
Bookings
Share
Completed
93,000
62.0%
Cancelled by Driver
27,000
18.0%
No Driver Found
10,500
7.0%
Cancelled by Customer
10,500
7.0%
Incomplete
9,000
6.0%
Target: Cancellation_Flag = 1 for every status except Completed
(57,000 bookings, 38.0%).
Not-completed rate barely moves with booking-time factors:
Vehicle type: 37.45% (Uber XL) to 38.56% (Go Sedan)
Booking hour: 36.30% (02:00) to 39.12% (01:00); peak demand hours
  (17:00–19:00) sit at 37.88–38.56%, no worse than average
Month: 37.44% (April) to 38.54% (July)
Day of week: 37.60% (Saturday) to 38.47% (Monday)
Pickup location varies more (33.73% Welcome to 45.32% Vinobapuri,
  locations with ≥500 bookings), but this does not generalise to the
  test set — the models still score at chance, so treat single-location
  extremes cautiously.
Descriptive only (post-outcome, never model inputs): among completed
rides, payment was UPI 44.98%, Cash 24.85%, Uber Wallet 12.05%,
Credit Card 10.02%, Debit Card 8.09%; median booking value ₹414 and
median ride distance 26.02 km.
!Booking outcomes
!Rate by vehicle
!Rate by hour
!Rate by month
!Rate by weekday
Method
Features (known at booking time only): hour, day of week, month,
  weekend flag, vehicle type, pickup location, drop location.
Excluded as leakage: booking status, cancelled/incomplete flags and
  reasons, Avg VTAT/CTAT, booking value, ride distance, driver/customer
  ratings, payment method, and IDs.
Stratified 80/20 train/test split (random_state=42): 120,000 train,
  30,000 test, same 62/38 class mix in both.
Preprocessing (scaling + one-hot encoding) inside an sklearn
  Pipeline, fitted on training data only.
Models: Logistic Regression, Random Forest (300 trees, depth 12),
  XGBoost (300 trees, depth 6).
Baseline: always predicting "Completed" gives 62.00% accuracy —
  accuracy alone is misleading here, which is why ROC-AUC/PR-AUC matter.
Results (test set, 30,000 bookings)
Model
Accuracy
Precision
Recall
F1
ROC-AUC
PR-AUC
Baseline (always Completed)
0.6200
—
0.0000
—
0.5000
—
Logistic Regression
0.6200
0.0000
0.0000
0.0000
0.4984
0.3837
Random Forest
0.6200
0.0000
0.0000
0.0000
0.5016
0.3864
XGBoost
0.6191
0.4247
0.0069
0.0136
0.5024
0.3848
Confusion matrices (rows = actual Completed / Not completed,
columns = predicted Completed / Not completed):
Logistic Regression: [[18600, 0], [11400, 0]]
Random Forest: [[18600, 0], [11400, 0]]
XGBoost: [[18493, 107], [11321, 79]]
Logistic Regression and Random Forest never predict "not completed" at
the default 0.5 threshold — their probabilities never cross it — so
precision/recall/F1 are 0 and accuracy just equals the baseline.
PR-AUC ≈ 0.384 is also at the no-skill level (the positive class is
38% of the data). Full numbers: results.json.
!Model ROC-AUC
Interpretation and limitations
Booking-time fields in this dataset do not predict completion. A
  useful real system would need live signals known before assignment:
  nearby driver supply, pickup ETA, surge pricing, weather and traffic.
  None are in this dataset.
Flat rates everywhere and exactly round status counts
  (93,000 / 27,000 / 10,500 / 10,500 / 9,000) suggest simulated data;
  do not present findings as real Uber behaviour.
A time-based split and probability-threshold tuning are natural next
  steps, but with ROC-AUC at chance they would not rescue this dataset.
Run it yourself in VS Code (macOS)
See VSCODE_STEPS.md for the click-by-click version.
Short version, in the VS Code terminal inside this folder:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analysis.py
Or open uber_cancellation_analysis.ipynb and run the cells top to
bottom (select the .venv interpreter first: Cmd+Shift+P →
"Python: Select Interpreter"). Your metrics should match the table
above, allowing tiny differences from library versions.
Files
analysis.py — simple, commented script; regenerates charts + results.json
uber_cancellation_analysis.ipynb — same analysis, step by step
requirements.txt — pandas, numpy, matplotlib, scikit-learn, xgboost
charts/ — six PNG charts
results.json — every number quoted above
VSCODE_STEPS.md — VS Code setup checklist for macOS
Resume bullet (honest version)
Analysed 150,000 NCR ride bookings during a one-month AIML internship;
identified target leakage in an initial cancellation model, rebuilt it
using only booking-time features with pipeline-based preprocessing and
a stratified hold-out split, and showed completion is not predictable
from booking-time fields in this dataset (ROC-AUC ≈ 0.50 vs 0.62
majority-class baseline accuracy).