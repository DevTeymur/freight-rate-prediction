# Freight Rate Prediction

Predicts the posted rate (price in $) of a truckload shipment from its route, distance,
equipment, weight, date and market signals.

- Training data: 48,000 loads, Jan – Oct 2025
- Final predictions: 12,000 loads, Nov – Dec 2025 → [`validation_predictions.csv`](validation_predictions.csv)
- December chart: one fixed load (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb), priced for every day in December

## Results

Validated with a **time-based split**: train on earlier months, test on the two months after.
This mirrors the real task, where every load to predict lies after the training period.

| Model | Split A: train Jan–Jun, test Jul–Aug | Split B: train Jan–Aug, test Sep–Oct |
|---|---:|---:|
| Baseline: median rate per mile × distance | 3.80% | 3.68% |
| Plain LightGBM | 2.62% | 1.98% |
| Formula + LightGBM | 2.36% | 1.42% |
| **Formula + LightGBM + lane memory (final)** | **2.32%** | **1.33%** |

MAPE (mean absolute % error). On split B, the final model's average miss is $31 per load,
compared with $79 for the baseline. On loads touching 8 cities hidden from training, it scores 1.49%.

![December chart](scorer_results/candidate_december.png)

The December line shows a weekly market wave and a rise towards Dec 31, which is the end of a quarter.
The size of that rise (+1.8%) matches the quarter-end jump measured for Dry Van loads in the training data (+2.0%).

## How to run

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the notebooks in order in VS Code or Jupyter (`pip install jupyter` if you don't have it).
Notebook 02 must run before 03, 04 and 05.

| Notebook | What it does | Output |
|---|---|---|
| `01_data_exploration` | Explores the data, finds data-quality issues and time patterns | — |
| `02_data_cleaning` | Cleans train and validation, prepares the December inputs | `data/processed/` (not in git) |
| `03_split_and_baseline` | Time-based split and baseline model | — |
| `04_models` | Compares the models; about 4 minutes | — |
| `05_final_predictions` | Trains on all data, writes predictions, runs `score.py` | `validation_predictions.csv`, `data/december_chart_inputs.csv`, `scorer_results/candidate_december.png` |

To run everything from the command line instead (needs `jupyter`):

```bash
cd notebooks
for nb in 01_data_exploration 02_data_cleaning 03_split_and_baseline 04_models 05_final_predictions; do
  jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
cd ..
```

Notebook 05 already runs the scorer. To run it by hand:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Approach

### Data cleaning (notebook 02)

| Issue | Rows (train / validation) | Fix |
|---|---|---|
| Negative weights | 292 / 145 | Use the absolute value. These loads are priced like normal loads at that weight. |
| Missing weights | 297 / 165 | Train: drop. Validation: train median + flag. No other column predicts weight. |
| Weights capped at 47,500 lb | ~1,200 / 301 | Keep + flag. The true weight may be higher. |
| Missing market_index | 374 / 249 | That day's average. market_index is a daily level plus small per-load noise. |
| Impossible prices (2–6× off similar loads) | 677 / — | Drop from train. An empty gap separates them from normal prices. |

Validation keeps all 12,000 rows. Only its input columns are fixed, never its IDs.

### Validation (notebook 03)

Expanding-window time split with two folds. Split B is the main one: two months ahead with a
quarter end inside, just like Nov–Dec. A random split would let the model see the same days it
is tested on and would overstate accuracy.

### Model (notebook 04)

1. **Formula:** linear regression on log(price). It carries the patterns that must continue into
   future months: distance curve, equipment, weight, market_index, a slow upward price trend
   and a quarter-end ramp.
2. **LightGBM correction:** fitted on what the formula gets wrong (weight curve, location,
   interactions). It gets no absolute date, so it cannot freeze prices at October levels.
   `days_to_quarter_end` may only interact with equipment. The data has only three quarter ends,
   and without this rule the trees learned accidental patterns that erased the quarter-end jump
   for some loads.
3. **Lane memory:** some lanes are consistently pricier or cheaper than expected. Their
   out-of-fold error is stable over time (correlation 0.64). Each lane gets its average error,
   shrunk towards 0 when it has few loads. New lanes get 0.

Coordinates are used instead of city names, because 8 validation cities never appear in training.

### December chart inputs

The December file has no `market_index` or `quote_signal`. They are filled with the daily
average of the real December loads in `validation.csv`, which has at least 163 loads per day.
These are input columns only. No validation prices exist or are used.

### Known limitations

- The price trend is assumed to continue at the Jan–Oct pace. With a weaker trend (half slope
  or frozen after October), December predictions would be 0.5–0.9% lower (notebook 05, section 6).
- On split A, trained on only six months, the model is 1.7% too high on average, because it learned
  a steeper trend than what followed. With more history (split B) the bias is −0.5%.
- Things tried and not kept: holiday features (no effect in the data), city-level corrections
  (effects of about 0.2%), seed averaging and other loss functions (no gain), sequence models
  such as LSTM (loads are independent rows, not a time series).

## Repository

```
data/                 assessment data (+ processed/ after notebook 02, not in git)
docs/                 assessment instructions
notebooks/            01 – 05, run in order
scorer_results/       December chart from score.py
score.py              scorer provided with the assessment
validation_predictions.csv
requirements.txt
```
