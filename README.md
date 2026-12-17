<div align="center">

# SentimentBench

**A desktop workstation that trains, benchmarks and live-tests financial sentiment models, side by side.**

Naive Bayes &nbsp;·&nbsp; BERT &nbsp;·&nbsp; FinBERT &nbsp;·&nbsp; Calibrated Ensemble

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/UI-PySide6%20%2F%20Qt-41CD52?logo=qt&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)

</div>

<p align="center">
  <img src="docs/benchmark.png" alt="Benchmark: accuracy, macro-F1, ROC-AUC and MCC for Naive Bayes, BERT, FinBERT and the Ensemble, plus calibration error and per-source F1" width="100%">
</p>

SentimentBench answers one question properly: **which sentiment model should you trust on financial text, and how far?**
It fine-tunes three very different models on the same labelled data, evaluates them on one shared held-out test set
with significance tests and calibration, and then runs the same models on live headlines for any company you search,
next to real market data.

> **Best model in the included benchmark: FinBERT** with 95.2% accuracy and 0.940 macro-F1 on 2,489 held-out sentences.

## Highlights

- **A fair, reproducible comparison.** One dataset hash, one fixed split (70 / 15 / 15, seed 42), identical test set for every model.
- **More than accuracy.** Macro-F1, ROC-AUC, log-loss, Brier score, MCC, Cohen's kappa, exact McNemar significance tests between models, and the most confident mistakes of each model.
- **Honest confidence.** Temperature scaling is fitted per model on the validation split, and expected calibration error (ECE) is reported before and after.
- **Leakage audit.** Test rows that are near-duplicates of training rows are detected (TF-IDF cosine ≥ 0.9) and a "clean subset" F1 is reported next to the headline number.
- **Live demo, kept separate.** Live news is never used for training or for the official metrics.
- **A real workstation UI.** Dockable panels, seven workspace presets, a ticker tape, a command line, a custom-painted candlestick chart, light and dark themes.

## How it works

SentimentBench keeps two layers strictly apart, so the live demo can never leak into the official numbers.

```mermaid
flowchart LR
    subgraph A["Layer A: Research (official comparison)"]
        D["Labelled CSV"] --> C["Clean and split<br/>70 / 15 / 15"]
        C --> T["Train / fine-tune<br/>NB, BERT, FinBERT"]
        T --> K["Calibrate on<br/>validation split"]
        K --> E["Evaluate on held-out<br/>test set"]
        E --> R["Metrics, tests,<br/>training_report.json"]
    end
    subgraph B["Layer B: Live demo (inference only)"]
        S["Ticker search"] --> N["NewsAPI headlines"]
        N --> I["Same models,<br/>no training"]
        S --> M["Alpaca market data"]
        I --> V["Verdicts, signal,<br/>chart markers"]
        M --> V
    end
    K -. "saved models" .-> I
```

## Results

Held-out test set of **2,489** sentences from `data/financial_mix.csv` (16,587 rows: 11,610 train / 2,488 validation / 2,489 test).
Calibrated ECE is shown; lower is better.

| Model | Accuracy | Macro-F1 | ROC-AUC | MCC | F1 (clean subset) | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Naive Bayes (TF-IDF + MultinomialNB) | 78.6% | 0.701 | 0.884 | 0.574 | 0.696 | 0.026 |
| BERT (`bert-base-uncased-SST-2`, fine-tuned) | 93.0% | 0.916 | 0.983 | 0.869 | 0.915 | 0.021 |
| **FinBERT** (`ProsusAI/finbert`, fine-tuned) | **95.2%** | **0.940** | **0.990** | **0.910** | **0.940** | **0.013** |
| Ensemble (soft vote, F1-weighted) | 94.7% | 0.933 | 0.986 | 0.900 | 0.932 | 0.078 |

What the numbers say, and what they do not:

- **FinBERT beats BERT and Naive Bayes, and the gaps are significant.** Exact McNemar tests give p < 1e-6 for FinBERT vs BERT and p < 1e-85 vs Naive Bayes.
- **FinBERT vs the Ensemble is not significant** (p = 0.079), so the ensemble is reported alongside the single models but never crowned the best single model.
- **The ensemble is the worst calibrated of the four** (ECE 0.078, against 0.013 for FinBERT). Temperature scaling applies to the three base models only.
- **Leakage is small but measured:** 2.9% of test rows are near-duplicates of training rows, and every model's clean-subset F1 stays within about 0.01 of its headline F1.
- **Both transformers hold up on both sources** (FinBERT macro-F1 0.939 on Financial PhraseBank, 0.942 on Twitter finance news). Naive Bayes drops most on formal PhraseBank sentences (0.640).
- These are single-run, single-seed numbers on one dataset, not a claim about every financial text.

The full report, including per-source and pairwise results, is in [`training_report.json`](training_report.json) and in the **Model Lab** workspace.

## The workstation

| Workspace | Shortcut | What it is for |
|---|---|---|
| **Monitor** | `Ctrl+1` | Watchlist, chart, news feed, model verdicts and a mini signal for the active symbol |
| **Charts** | `Ctrl+2` | Full-size price chart with studies, period statistics and the headlines on the selected bar |
| **Model Lab** | `Ctrl+3` | Leaderboard, metric comparison, dataset and splits, calibration, accuracy by source, insights, training |
| **News Desk** | `Ctrl+4` | Headline feed, per-headline model detail, sentiment of recent headlines, coverage summary |
| **Scanner** | `Ctrl+5` | Rescan the active watchlist and rank it by consensus score, model agreement and headline count (inference only) |
| **Signal** | `Ctrl+6` | Sentiment gauge, per-model contribution, confidence, and the headlines driving the call |
| **Playground** | `Ctrl+7` | Score any text with every model and see word-level contributions |

**Chart:** candles, line or area; SMA 20 / 50; Bollinger bands; volume; a sentiment pane; news markers coloured by model consensus;
snapped crosshair with tooltip; scroll to zoom, drag to pan, `Shift`+drag to measure, double-click to reset; save as PNG.

**Command line (`Ctrl+K`):** type a ticker to analyse it, or `:workspace charts`, `:theme dark`, `:theme light`.

| Shortcut | Action |
|---|---|
| `Ctrl+1` … `Ctrl+7` | Switch workspace |
| `Ctrl+K` | Focus the command line |
| `Ctrl+Shift+P` | Panel picker |
| `Ctrl+D` | Toggle dark / light |
| `F5` | Refresh |

Panels can be exported to CSV from **File → Export panel as CSV**.

## Quick start

**Requirements:** Python 3.10+ (developed on 3.13). A CUDA GPU is used automatically when available and strongly recommended
for fine-tuning; CPU works but is slow.

```bash
git clone https://github.com/suup1/SentimentBench_V4.git
cd SentimentBench_V4

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # Windows: copy .env.example .env
# open .env and add your keys
```

| Key | Used for | Where to get it |
|---|---|---|
| `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` | Prices and charts (market data only; the app never places trades) | [alpaca.markets](https://alpaca.markets) |
| `NEWS_API_KEY` | Live headlines | [newsapi.org](https://newsapi.org) |

Both have free tiers. Without keys the app still runs; the affected panels show a clear banner instead of failing silently.

### Train the models

Trained BERT and FinBERT weights are **not** stored in this repository (they are about 420 MB each), so train them once:

```bash
python main.py
```

Then choose **Tools → Run full pipeline**: it loads the dataset, trains (skipping any model that is already saved and fresh),
evaluates, and jumps to the results. Training can be cancelled mid-epoch. Saved models are reloaded on later launches
until the dataset changes (detected through a content hash stored with each model).

To reproduce the benchmark above, point the app at the mixed dataset in `.env` before training:

```ini
SENTIMENTBENCH_DATASET_PATH=data/financial_mix.csv
```

## Data and licensing

| File | Rows | Contents |
|---|---:|---|
| `data/financial_mix.csv` | 16,587 | Financial PhraseBank (≥ 50% annotator agreement, 4,838 rows) merged with Twitter Financial News Sentiment (11,749 rows). Columns: `text`, `sentiment`, `source` |
| `data/all-data.csv` | 32,583 | Labelled financial text with columns `sentiment`, `text`, balanced at 10,861 rows per class |

Any CSV with a text column and a sentiment column works; labels such as bullish and bearish are mapped automatically, and the
detected schema is shown before training.

**The MIT license covers the code in this repository, not the data.** Financial PhraseBank (Malo et al., 2014) is released under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/): non-commercial use only, with share-alike. If you want to use the
data commercially, contact its authors. Check the dataset card of Twitter Financial News Sentiment (`zeroshot/twitter-financial-news-sentiment`)
for its terms.

## Training and evaluation details

| Setting | Value |
|---|---|
| Split | 70 / 15 / 15, stratified, seed 42 |
| Transformers | 3 epochs, batch 16, max 128 tokens, learning rate 2e-5, 6% linear warm-up |
| Training tricks | Dynamic padding, mixed precision on CUDA, per-epoch validation, early stopping, best epoch restored |
| Naive Bayes | Grid search over n-grams and smoothing on the validation split |
| Calibration | Temperature scaling per model, fitted on validation only |
| Ensemble | Weighted average of the three calibrated models, weights proportional to validation macro-F1 |

All hyper-parameters live in [`config.py`](config.py) and can be edited from the Dataset & Training panel.

## Buy / Sell / Hold signal

The Signal workspace turns live headline predictions into one call. Each model's net sentiment (mean of P(positive) − P(negative))
is averaged across Naive Bayes, BERT and FinBERT, with newer headlines weighted higher (72-hour half-life), off-topic headlines
down-weighted, and near-duplicate syndicated headlines removed. Net sentiment above +15 reads as **Buy**, below −15 as **Sell**,
otherwise **Hold**, with confidence reduced when the models disagree. Thresholds are in `config.py`.

> **Not investment advice.** This is a descriptive sentiment signal built for research and education. It is never combined with price
> data, it has not been shown to predict returns, and it should not be used to make trading decisions.

## Project structure

```
main.py                 entry point (splash, theme, workstation window)
config.py               all configuration, no logic, no secrets
logger.py               shared logging

core/                   framework-free logic
  dataset.py            load, validate, clean, split, content-hash the CSV
  preprocessing.py      text cleaning (separate rules for classical and transformer models)
  trainer.py            train / load / staleness check for every model
  evaluator.py          metrics, McNemar tests, leakage audit on the shared test set
  calibrate.py          temperature scaling
  comparator.py         best-model selection and live per-headline agreement
  rating.py             Buy / Sell / Hold from live headlines
  news_api.py           NewsAPI client with every failure mode handled
  alpaca_data.py        Alpaca market-data client (no trading endpoints)
  stock_search.py       company and ticker resolution
  workers.py            QThread workers so the UI never blocks

models/                 Naive Bayes, BERT, FinBERT, Ensemble, optional VADER reference
ui/                     theme, shared widgets and the dockable workstation (ui/v4)
data/                   example datasets
scripts/                make_results_figure.py renders docs/benchmark.png from the report
docs/                   figures used in this README
```

## Regenerating the results figure

```bash
python scripts/make_results_figure.py
```

Every number in `docs/benchmark.png` is read from `training_report.json`.

## Limitations

- Sentiment is not price direction. Models trained on sentence-level labels say how a headline reads, not what a market will do.
- Results are from a single training run and one dataset mix; a different split or seed will move the numbers.
- NewsAPI free-tier results are limited in volume and recency, which limits how much a live signal can say.
- The default BERT checkpoint was pretrained on movie reviews (SST-2) and fine-tuned here on financial text.

## Authors

Built by [@suup1](https://github.com/suup1) and [@SahSin05](https://github.com/SahSin05).

## License

Code released under the [MIT License](LICENSE). Datasets keep their own licenses, see [Data and licensing](#data-and-licensing).

## Acknowledgements

[ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) · [textattack/bert-base-uncased-SST-2](https://huggingface.co/textattack/bert-base-uncased-SST-2) ·
[Hugging Face Transformers](https://github.com/huggingface/transformers) · [PySide6](https://doc.qt.io/qtforpython-6/) ·
[scikit-learn](https://scikit-learn.org) · [Alpaca](https://alpaca.markets) · [NewsAPI](https://newsapi.org) ·
Financial PhraseBank by Malo et al. · Twitter Financial News Sentiment by zeroshot
