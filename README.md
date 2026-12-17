# SentimentBench

A desktop financial NLP and market-intelligence application. Its primary
purpose is a **model comparison system**: it trains, evaluates, and
compares three sentiment-analysis models — TF-IDF + Multinomial Naive
Bayes, BERT, and FinBERT — and then demonstrates them live on current
financial news for any user-searched company, alongside real/historical
market data from Alpaca.

## What's new in 3.0

**Look and feel**
- New design system (`ui/theme.py`, `ui/widgets.py`): one palette, card layout, pill tab bar, and a
  **light / dark theme** (toggle with the header button or `Ctrl+D`; the choice is remembered). Charts
  follow the theme too.
- Overview and Live News use **stacked sentiment bars** instead of monospace text rows; the Rating tab has a
  **score gauge** with the Sell/Hold/Buy zones and signed per-model bars; the Market tab has a one-click
  range selector and an interactive chart (see below).
- Model Comparison highlights the best value in every metric column, uses consistent per-model colours, and
  highlights the winning bar.
- Header status chips show at a glance: selected company, models ready/stale, market-data and news key status,
  compute device. Missing API keys produce a clear banner instead of failing silently.

**Operability**
- **Run full pipeline** button: load dataset → train (skipped if fresh saved models exist) → evaluate → jump to
  results, in one click. Training can be **cancelled** mid-epoch (partial weights are discarded, saved models
  are reloaded) and shows an ETA.
- Period changes and *Refresh latest* no longer freeze the window (they used to call Alpaca on the UI
  thread). The search button is disabled while a search runs, with live stage messages in the status bar.
- Searching before the models are ready offers to open the Dataset & Training tab. Lower-case tickers
  (`msft`) now resolve. Search history autocompletes.
- Live News can be **filtered, sorted and exported to CSV**; Model Comparison exports its tables to CSV.
- Window size, last tab, theme and recent searches persist between launches. Closing mid-training asks first.
- First-run checklist on the Overview tab; disabled buttons explain why.

**Interactive price chart** (`ui/chart_canvas.py`, rewritten in v3 — no longer depends on mplfinance internals)
- Hover anywhere: snapped crosshair, price tag on the y-axis, date tag on the x-axis, and a tooltip with
  O/H/L/C, change, volume, SMA values and any headlines published that day. The full readout also shows under the chart.
- Drag to pan, scroll to zoom at the cursor, double-click to reset; the y-axis auto-fits the visible bars.
- **Shift + drag** measures change, % and bar count between two points.
- Candles / Line / Area; SMA 20, SMA 50, Bollinger bands, volume panel (toggle buttons).
- **News markers**: every fetched headline is placed on the bar it was published on, coloured by the three models'
  consensus sentiment, with a descriptive same-bar-return summary (small samples — not a predictive signal).
- Period statistics (high, low, return, volatility, average volume), *Save PNG*, and optional 30 s price auto-refresh.

| Shortcut | Action |
|---|---|
| `Ctrl+K` / `Ctrl+L` | Focus the search box |
| `Ctrl+1` … `Ctrl+6` | Switch tab |
| `F5` | Refresh latest price (Market tab) or re-run the search |
| `Ctrl+D` | Toggle light / dark |

## Two layers, kept strictly separate

- **Layer A — Research**: `all-data.csv` → clean → split → train/fine-tune
  → evaluate on a held-out test set → objective metrics/confusion
  matrices/best-model. This is the *official* comparison.
- **Layer B — Live demo**: user search → NewsAPI headlines → same three
  models run inference (not training) → live agreement/aggregate
  sentiment, shown beside Alpaca market data.

Live news is never used to train models or to compute the official
metrics; the official test set is never used to tune the live demo.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env      # then fill in your keys
```

Required accounts/keys (all free-tier compatible):
- **Alpaca** (market data only — this app never places trades): https://alpaca.markets
- **NewsAPI**: https://newsapi.org

### Dataset

Place your labelled CSV (e.g. the Financial PhraseBank-style
`all-data.csv`, columns/label-format auto-detected — no header assumed)
at `data/all-data.csv`, or point `SENTIMENTBENCH_DATASET_PATH` in `.env`
at wherever it currently lives (e.g. your original Windows research
folder). `config.DATASET_PATH` is the single source of truth — the path
is never hard-coded elsewhere in the codebase.

## Run

```bash
python main.py
```

On first launch: go to **Dataset & Training** and click **Run full pipeline**
(or **Load Dataset** → **Train Models** step by step). BERT/FinBERT fine-tuning uses GPU automatically if
`torch.cuda.is_available()`, otherwise CPU (this is displayed in the
GUI and will be noticeably slower — reduce epochs/batch size in
`config.py` if needed, or accept the pretrained-fallback the app uses
automatically if fine-tuning fails on your hardware; a fallback is
always clearly labeled "NOT fine-tuned", never silently reported as
trained). Training does **not** happen automatically on every launch —
once saved, models are loaded from disk until you explicitly retrain
or the dataset changes (detected via a content hash stored in each
model's metadata).

Then use the search bar to look up any company/ticker (not restricted
to a fixed list) and explore the Overview, Buy/Sell Rating, Live News,
and Market Data tabs.

### Buy / Sell Rating tab

Converts the same three-model live headline predictions shown on Live
News into a single BUY / SELL / HOLD call: each model's (Positive % -
Negative %) on the current headlines is averaged equally across Naive
Bayes, BERT, and FinBERT, then compared against fixed thresholds
(`config.RATING_BUY_THRESHOLD` / `RATING_SELL_THRESHOLD`). Confidence
is downgraded whenever the three models disagree headline-by-headline.
It is a sentiment-derived signal only — never fused with price data,
and always labeled as not investment advice (see `core/rating.py`).

## Project layout

```
main.py               entry point
config.py              configuration only (no logic, no hard-coded secrets)
logger.py               shared logging setup

core/
  dataset.py            load/validate/clean/split the labelled CSV
  preprocessing.py       text cleaning (separate rules for classical vs transformer models)
  trainer.py             orchestrates train/load/staleness-check for all 3 models
  evaluator.py            offline metrics on the shared held-out test set
  comparator.py           best-model selection + live per-headline agreement/aggregation
  news_api.py              NewsAPI client, all failure modes handled
  alpaca_data.py            Alpaca MARKET DATA client only (no trading endpoints)
  stock_search.py            company/ticker resolution, not a fixed list
  workers.py                  QThread workers (dataset, training w/ cancel, evaluation, live analysis, market) so the GUI never blocks

models/
  naive_bayes_model.py    TF-IDF + MultinomialNB, joblib persistence
  _transformer_base.py     shared BERT/FinBERT fine-tune/eval/save/load logic
  bert_model.py              textattack/bert-base-uncased-SST-2
  finbert_model.py            ProsusAI/finbert
  vader_baseline.py            optional reference only, never a training-label source

ui/
  theme.py           colour palettes (light/dark) + the application stylesheet
  widgets.py         shared widgets: stat tiles, sentiment bar, score gauge, chips
  main_window.py    header/search + tabs + all signal wiring
  overview_view.py, model_comparison_view.py, news_view.py,
  market_view.py, training_view.py   one file per tab
```

## Notes on scope

- This build fetches your real `all-data.csv` schema at inspection
  time (`core/dataset.py:inspect_dataset`) rather than assuming a
  column layout — check the Dataset & Training tab after **Load
  Dataset** to confirm it detected your text/label columns correctly
  before training. If it guesses wrong, adjust the candidate column
  names at the top of `core/dataset.py`.
- Fine-tuning both transformers on a full financial dataset is
  meaningfully heavy compute. Start with a small `EPOCHS`/`BATCH_SIZE`
  in `config.py` for a first end-to-end smoke test, then scale up.
- VADER is included as an optional fourth reference and is always
  labeled "VADER Baseline" wherever it appears — it is not part of the
  three-model comparison and never generates training labels.

## v3 ML upgrades

- **Calibrated probabilities** – temperature scaling fitted per model on the *validation* split (accuracy unchanged, confidence honest). Stored in each model's `metadata.json`; the reliability diagram and ECE (raw vs calibrated) are in Model Comparison.
- **Soft-vote Ensemble** – weighted average of the three calibrated models (weights ∝ validation macro-F1, `trained_models/ensemble.json`). Reported alongside the single models but never crowned "best single model".
- **Fairer evaluation** – ROC-AUC, log-loss, Brier, MCC, Cohen's κ, exact McNemar significance tests between models, most-confident-mistake lists, and a train/test near-duplicate leakage audit with a "clean subset" F1. Inference is batched (dynamic padding, fp16 on CUDA).
- **Better training (applies on retrain)** – Naive Bayes grid-searches n-grams and smoothing on validation; BERT/FinBERT use dynamic padding, warm-up, mixed precision, per-epoch validation, early stopping and restore the best epoch. Hyper-parameters are editable in the Dataset & Training tab.
- **Rating** – probability-weighted net sentiment with recency half-life and off-topic down-weighting; near-duplicate syndicated headlines are removed; VADER/Ensemble no longer inflate the "3/3 agreement" count.
- **Playground tab** – score any headline(s) with every model and see word-level contributions (occlusion attributions).

## v3 presentation upgrades

- **Overview tab** – animated hero, one-click example tickers, live model leaderboard, consensus gauge and auto-written insights (`ui/overview_widgets.py`, `ui/overview_view.py`).
- **Live training dashboard** – loss curve, progress ring, optimizer telemetry, morphing confusion matrix, Naive Bayes grid heat-map, and a full-screen Showcase mode (`ui/training_dashboard.py`).
- **Model Comparison tab (redesigned)** – a findings-first report: verdict banner, plain-English key findings (`core/findings.py`, each sentence restates a measured number), model scorecards, metric bars, per-class heat-grid, normalised confusion matrices, reliability diagram, pairwise McNemar matrix, most-confident-mistakes table, and the full numeric tables collapsed at the bottom (`ui/comparison_widgets.py`, `ui/model_comparison_view.py`).
- **Datasets** – any CSV with text + sentiment columns works (labels such as bullish/bearish are mapped); `data/financial_mix.csv` merges Financial PhraseBank (50% agreement) with Twitter Financial News Sentiment.
