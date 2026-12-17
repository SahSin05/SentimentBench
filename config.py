"""
config.py

Configuration ONLY. No business logic here.

All secrets come from environment variables (loaded from a local .env file
via python-dotenv if present). Nothing here is hard-coded except defaults
that are not secrets (paths, hyperparameters, limits).
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv is optional at runtime if the user sets real env vars instead.
    pass

BASE_DIR = Path(__file__).resolve().parent

# ------------------------------------------------------------------
# Secrets - NEVER hard-code these, never log them.
# ------------------------------------------------------------------
ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")
# ------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------
# Default is the local project-relative copy. Override with the
# SENTIMENTBENCH_DATASET_PATH env var if the CSV lives elsewhere
# (e.g. the original Windows research folder).
DATASET_PATH = Path(
    os.environ.get(
        "SENTIMENTBENCH_DATASET_PATH",
        str(BASE_DIR / "data" / "all-data.csv"),
    )
)

# Fallback path documented for the user's original research machine.
# Not used automatically - DATASET_PATH above is authoritative and
# configurable precisely so this string never has to be scattered
# through the codebase.
LEGACY_DATASET_PATH_HINT = (
    r"C:\Users\siddh\Downloads\education and jobs-20241112T202013Z-001"
    r"\education\Institutional Academics\Mini-Project\all-data.csv"
)

# ------------------------------------------------------------------
# Storage paths
# ------------------------------------------------------------------
TRAINED_MODEL_PATH = BASE_DIR / "trained_models"
NAIVE_BAYES_MODEL_DIR = TRAINED_MODEL_PATH / "naive_bayes"
BERT_MODEL_DIR = TRAINED_MODEL_PATH / "bert"
FINBERT_MODEL_DIR = TRAINED_MODEL_PATH / "finbert"
CACHE_PATH = BASE_DIR / "cache"
LOG_PATH = BASE_DIR / "logs"

for _p in (TRAINED_MODEL_PATH, NAIVE_BAYES_MODEL_DIR, BERT_MODEL_DIR,
           FINBERT_MODEL_DIR, CACHE_PATH, LOG_PATH, DATASET_PATH.parent):
    _p.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Model identifiers
# ------------------------------------------------------------------
BERT_MODEL_ID = "textattack/bert-base-uncased-SST-2"
FINBERT_MODEL_ID = "ProsusAI/finbert"

# ------------------------------------------------------------------
# Training parameters (overridable from the Dataset & Training tab)
# ------------------------------------------------------------------
RANDOM_SEED = 42
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

BATCH_SIZE = 16
MAX_TOKEN_LENGTH = 128
LEARNING_RATE = 2e-5
EPOCHS = 3
EARLY_STOP_PATIENCE = 1   # stop after this many epochs without validation macro-F1 improvement
WARMUP_RATIO = 0.06       # fraction of steps used for linear LR warm-up

# ------------------------------------------------------------------
# Live data settings
# ------------------------------------------------------------------
NEWS_ARTICLE_LIMIT = 20
NEWS_LANGUAGE = "en"
NEWS_LOOKBACK_DAYS = 7

DEFAULT_CHART_PERIOD = "1M"
CHART_PERIODS = ["1D", "5D", "1M", "3M", "6M", "1Y", "5Y"]

# Only used to pre-fill the search box on first launch. Does NOT
# restrict what the user can search for.
DEFAULT_EXAMPLE_TICKER = "MSFT"

# ------------------------------------------------------------------
# Comparison / evaluation
# ------------------------------------------------------------------
PRIMARY_COMPARISON_METRIC = "f1_macro"
CLASS_LABELS = ["negative", "neutral", "positive"]  # confirmed against
# the actual dataset at load time in core/dataset.py; not assumed blindly.

APP_NAME = "SentimentBench"
APP_VERSION = "3.0.0"

# ------------------------------------------------------------------
# Buy/Sell rating (Layer B live demo only - never used as trading
# advice, see core/rating.py docstring)
# ------------------------------------------------------------------
# Net sentiment score = (positive% - negative%) per model, averaged
# equally across the three core models. Thresholds on that -100..100
# scale decide the label.
RATING_BUY_THRESHOLD = 15.0
RATING_SELL_THRESHOLD = -15.0
# Below this full-agreement rate, the rating is downgraded to "reduced
# confidence" even if the score clears a threshold, since the three
# models are not telling a consistent story.
RATING_LOW_CONFIDENCE_AGREEMENT = 40.0

# ------------------------------------------------------------------
# v3 rating refinements (Layer B only)
# ------------------------------------------------------------------
# Score each model by mean(P(positive) - P(negative)) over headlines
# instead of counting hard labels, so a 0.51-confidence "positive" no
# longer counts the same as a 0.99 one.
RATING_USE_PROBABILITIES = True
# Newer headlines count more: weight = 0.5 ** (age_hours / half_life).
RATING_RECENCY_HALF_LIFE_HOURS = 72.0
# Headlines that never mention the company/ticker get this weight (1.0 = ignore relevance).
RATING_OFFTOPIC_WEIGHT = 0.5
# Collapse near-identical syndicated headlines before scoring.
NEWS_DEDUPE_JACCARD = 0.8
# Test rows whose TF-IDF cosine similarity to any training row is >= this are "near-duplicates".
LEAKAGE_COSINE_THRESHOLD = 0.9
