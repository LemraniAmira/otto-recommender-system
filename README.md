# OTTO Multi-Objective Recommender System

Solution for the Kaggle competition [OTTO - Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system).

For each test session, the model predicts up to 20 products (`aid`) for each of 3 actions: **clicks**, **carts** and **orders**.
The score is `0.10 * Recall@20(clicks) + 0.30 * Recall@20(carts) + 0.60 * Recall@20(orders)`.

## Results

| Version | Validation | Public LB | Private LB |
|---|---|---|---|
| Baseline (recent items + popular) | 0.4728 | 0.47887 | 0.48002 |
| **Co-visitation (all + buy matrices)** | **0.5343** | **0.54504** | **0.54429** |

Validation breakdown (co-visitation): clicks 0.5059, carts 0.3810, orders 0.6156.

## Architecture

![Project architecture](architecture.png)

1. **Data:** the competition `train.jsonl` and `test.jsonl` files (sessions of events `session, aid, ts, type`).
2. **50% sampling:** the train file is streamed line by line and 50% of the sessions are kept (6.45M sessions, 108M events), so it fits in Kaggle's RAM. The full test set (1.67M sessions) is always kept. Data is saved as compact parquet (`int32` / `int8`).
3. **Validation split:** the last 7 days of train are held out. 100k sessions are cut at a random point: the events before the cut are the input, and the later events are the hidden truth (same rules as the competition: next click only for clicks, all items for carts and orders).
4. **Co-visitation matrices:** for each item, the top-20 items that appear near it in the same sessions.
   - `covis_all`: all events, 24-hour window, newer events weigh more. Used for **clicks**.
   - `covis_buy`: only carts and orders, 14-day window. Used (together with half of `covis_all`) for **carts and orders**.
5. **Scoring:** for each session, take its last items weighted by event type `(clicks 1, carts 6, orders 3)` and recency, add the neighbours' weights from the matrix, plus a boost for the session's own items, and keep the top 20.
6. **Fallback:** if a session has fewer than 20 candidates, fill with the globally most popular items.
7. **Output:** `submission.csv` with 3 rows per session (`<session>_clicks`, `<session>_carts`, `<session>_orders`).

## Files

| File | Description |
|---|---|
| `otto_recommender_results.ipynb` | Full pipeline with the outputs from the Kaggle runs |
| `architecture.png` | Architecture diagram |
| `README.md` | This file |

## How to reproduce

1. Join the competition on Kaggle (Late Submission) and create a notebook with the competition data attached.
2. Use a **CPU** session (no GPU needed).
3. Run the notebook cells in order. The long steps are the JSONL loading (about 15 min) and the matrix building (about 30 min); both save parquet files in `/kaggle/working`, so they can be reloaded after a restart.
4. Download `submission.csv` from the Output panel and submit it with **Late Submission -> Submit Predictions**.

## Notes

- Validation tracked the leaderboard closely (baseline 0.4728 validation vs 0.47887 public), so the validation split is reliable.
- Co-visitation added about +0.07 over the baseline using only 50% of the train sessions.
- Tuning `boost` and the type weights changed orders recall by less than 0.005. A reranker (for example LightGBM) on top of the candidates would be the next improvement, but it was not needed for this assignment.
