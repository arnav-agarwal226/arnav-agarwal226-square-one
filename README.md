# Square One Task — IITG.ai Freshers Recruitment

**Name:** [Your Name]  
**Roll Number:** [Your Roll Number]  

This repository contains my solution for **Task 1: Chess Player Rating (Elo) Prediction** from the IITG.ai Square One recruitment task.

---

## About the Problem

The goal of Task 1 is to predict the Elo ratings of both players (`white_elo` and `black_elo`) in online chess games using only the game logs—without any usernames or player histories. Since the data comes from messy, real-world exports, it has duplicate rows, duplicate `game_id`s, mixed data types, disguised missing values, provisional rating markers (`?`), inconsistent result text, and impossible move counts/outliers.

### Dataset Summary
| File | Rows | Columns | Details |
| :--- | ---: | ---: | :--- |
| `train.csv` | 144,134 | 8 | Game logs, move sequences (`moves_uci`, `moves_san`), metadata, and true Elo ratings |
| `test.csv` | 7,366 | 6 | Same game features without the Elo columns |
| `sample_submission.csv` | 14,732 | 2 | Required submission template (`{game_id}_white` and `{game_id}_black`) |

### Evaluation Metric
Submissions are scored with **Mean Absolute Error (MAE)** across all 14,732 player rating predictions (lower is better):

```text
MAE = (1 / N) * sum(|y_i - y_hat_i|)
```

*(Task 2, the optional Chess Bot Tournament bonus, is not included in this repo—this submission covers Task 1.)*

---

## Repository Structure

```text
your-github-username-square-one/
├── task1/
│   ├── submission.csv      # 14,732 predictions (columns: id, elo), no nulls
│   ├── solution.ipynb      # Full EDA, cleaning, feature engineering, validation, and training
│   └── requirements.txt    # Python packages needed to run the notebook
└── README.md
```

---

## My Approach (Task 1)

### 1. Data Cleaning
Before building any features or models, I went through `train.csv` (144,134 rows) to clean up the noise:

- **Exact duplicates:** Removed 142 exact duplicate rows (down to 143,992 rows).
- **Disguised missing values:** Replaced entries like `""`, `"?"`, `"none"`, `"null"`, `"nan"`, `"undefined"`, and `"None"` with proper `NA` values.
- **Duplicate `game_id`s:** Found 2,710 rows sharing duplicate `game_id`s. Instead of randomly dropping copies, I counted the non-null fields in each row and kept the cleanest, most complete version for each game (142,634 unique games left).
- **Elo ratings:** Stripped the provisional `?` markers from `white_elo` and `black_elo`, converted them to numbers, clipped negative values to 0, and filtered to realistic ratings between **400 and 3200** while removing games with empty `moves_uci` (141,921 rows left).
- **Move counts (`num_moves`):** Stripped text like `"moves"` and converted to numeric. The raw values had obvious errors (min `-10`, max `5000`, median `35`), so I clipped negatives to 0 and dropped 0-move games (141,278 rows left). During feature engineering, I replaced `num_moves` with the exact full-move count calculated from `moves_uci`.
- **Result normalization & reconstruction:** Standardized messy strings (e.g., `"1 - 0"`, `"white_won"`, `"WHITE WON"` → `1.0`; `"0-1"`, `"black won"` → `0.0`; `"1/2-1/2"`, `"draw"`, `"0.5-0.5"` → `0.5`), leaving 97,118 non-null results. To recover missing ones, I checked:
  1. Scores written at the end of `moves_san` (`1-0`, `0-1`, `1/2-1/2`).
  2. Checkmate (`#`) endings in `moves_san`, assigning the win using ply parity from `moves_uci` (odd plies = White won, even plies = Black won).
  
  This brought known results up to **139,197** rows. The remaining 2,081 missing values were flagged with `result_missing` and filled with `0.5`.

I applied the same disguised-null cleanup, result normalization/reconstruction, and move-count calculation to `test.csv` (7,366 games).

### 2. Exploratory Data Analysis
A few things jumped out right away:
- **White and Black ratings are almost identical:** Their distributions overlap tightly, with a Pearson correlation of **0.9933**.
- **Balanced matchmaking:** The rating difference (`white_elo - black_elo`) is almost symmetric around 0 across `[-400, 400]`.
- **Stronger players play longer games:** Grouping average Elo by game-length buckets (full moves) showed a clear upward trend from short games to long ones.

### 3. Feature Engineering (85 features total)
I pulled features from both move notations (`moves_uci` and `moves_san`) along with game metadata and move sequences:

- **UCI Move Stats (6):** `num_moves` (full moves), `unique_source_squares`, `unique_destination_squares`, `center_moves` (moves ending on `d4`, `e4`, `d5`, `e5`), `promotion_count`, and `avg_movement_distance` (average Manhattan distance per move).
- **SAN Move Stats (22):** After cleaning move numbers, annotations (`!`, `?`), and castling formatting (`0-0`/`0-0-0` → `O-O`/`O-O-O`), I counted captures, checks, checkmates, kingside/queenside castles, and per-piece move counts (`P`, `N`, `B`, `R`, `Q`, `K`) separately for White and Black.
- **Game Phase Stats (18):** Split each game into Opening (moves 1–10), Middlegame (moves 11–30), and Endgame (move 31+), counting moves, captures, and checks per color in each phase.
- **Metadata (13):** `result`, `result_missing`, and one-hot encoded `time_control` (11 columns; test columns aligned to match train).
- **Opening Moves (10 categorical):** The first 5 full moves in UCI format (`white_opening_1`..`5`, `black_opening_1`..`5`, filled with `"missing"` for shorter games), passed to CatBoost as native categorical features.
- **Opening Piece Development (12):** How many times pawns, knights, bishops, rooks, the queen, and the king moved from their starting squares during the first 5 full moves for each side.
- **Rate Ratios (2):** `cap_rate` (captures per full move) and `chk_rate` (checks per full move).
- **Text Sequence Predictions via Stacking (2):** Concatenated `moves_uci` and cleaned `moves_san` (move numbers removed) and vectorized 1–4 move n-grams using `TfidfVectorizer` (`max_features=150000`, `min_df=2`, `sublinear_tf=True`, `lowercase=False`). Using 5-fold out-of-fold CV (`KFold`, `shuffle=True`, `random_state=42`), I fit separate `Ridge(alpha=3.0, solver="lsqr")` models for White and Black Elo to produce leak-free `ridge_white` and `ridge_black` features.

### 4. Validation & Modeling
I used an 80/20 train/validation split (`random_state=42`): **113,022** training rows and **28,256** validation rows. Any remaining missing numeric values were filled with training-set medians only to avoid data leakage.

Here is how each model performed on the validation set:

| Model | Features | Target | White MAE | Black MAE | Combined MAE |
| :--- | :---: | :--- | ---: | ---: | ---: |
| CatBoost baseline (`depth=8`, `iter=2000`, `lr=0.03`) | 81 | Separate White & Black | 175.77 | 175.71 | 175.74 |
| 5-fold TF-IDF (1–4 n-grams) + Ridge (`alpha=3.0`) | Move text | Separate White & Black | 170.74 | 170.80 | ~170.77 |
| **CatBoost + OOF Ridge stacking** (`depth=7`, `iter=3000`, `lr=0.03`, early stopping) | **85** | **Average Elo** | **159.17** | **159.16** | **159.16** |

Because `white_elo` and `black_elo` have a 0.9933 correlation, training the final stacked CatBoost model on the average Elo `(white_elo + black_elo) / 2` and clipping predictions to `[400, 3200]` worked noticeably better and cut Combined MAE by **16.58 points** compared to the initial CatBoost baseline (stopping at iteration 2981 on the validation split).

### 5. Final Training & Submission
After validating the approach, I refit the full pipeline on all **141,278** cleaned training games:
- Recomputed full-data medians for imputation.
- Generated 5-fold out-of-fold `ridge_white` and `ridge_black` predictions on 100% of the training data.
- Trained the final `CatBoostRegressor` (`iterations=3000`, `depth=7`, `learning_rate=0.03`, `loss_function="MAE"`, `random_seed=42`).
- Fit TF-IDF + Ridge models on all training move text to create `ridge_white` and `ridge_black` for `test.csv`.
- Generated predictions clipped to `[400, 3200]`, merged them onto `sample_submission.csv` to keep the exact row order, and saved `submission.csv`.

Sanity check on the generated `submission.csv`:
- Shape: `(14732, 2)` (`id`, `elo`)
- Missing values: `0`

---

## How to Reproduce

1. Install the required packages:
   ```bash
   pip install -r task1/requirements.txt
   ```
   Main libraries used: `pandas`, `numpy`, `matplotlib`, `scikit-learn`, and `catboost`.

2. Place `train.csv`, `test.csv`, and `sample_submission.csv` in the `task1/` directory (or same working directory as `solution.ipynb`).

3. Run `task1/solution.ipynb` top to bottom to recreate the plots, validation scores, and `submission.csv`.
