"""
core/dataset.py

Owns everything about the labelled research dataset:
  - loading
  - validation (real inspection, no assumed schema)
  - cleaning
  - class-distribution reporting
  - reproducible train/val/test splitting

Nothing here talks to Alpaca, NewsAPI, or the GUI.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

import config
from logger import get_logger

log = get_logger(__name__)

# Known encodings for the classic Financial PhraseBank-style CSV.
_CANDIDATE_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1", "cp1252")

# Column-name candidates we will check for, in priority order.
# We do NOT assume the file has headers named "text"/"label" - we
# actively inspect and choose.
_TEXT_COLUMN_CANDIDATES = ["text", "headline", "sentence", "news", "title"]
_LABEL_COLUMN_CANDIDATES = ["label", "sentiment", "class", "target"]


# Common label spellings across public Kaggle financial-sentiment datasets.
_LABEL_ALIASES = {
    "positive": "positive", "pos": "positive", "bullish": "positive", "bull": "positive",
    "up": "positive", "buy": "positive", "good": "positive",
    "negative": "negative", "neg": "negative", "bearish": "negative", "bear": "negative",
    "down": "negative", "sell": "negative", "bad": "negative",
    "neutral": "neutral", "neu": "neutral", "none": "neutral", "hold": "neutral", "mixed": "neutral",
}


def normalize_labels(series: pd.Series) -> pd.Series:
    """Lower-case/strip and map known aliases (bullish -> positive, ...).
    Unknown values (e.g. bare 0/1/2 integers, whose meaning differs per
    dataset) are left untouched so inspect_dataset can refuse them with a
    clear message instead of guessing."""
    s = series.astype(str).str.strip().str.lower()
    return s.map(lambda v: _LABEL_ALIASES.get(v, v))


@dataclass
class DatasetReport:
    path: Path
    exists: bool
    total_records: int = 0
    text_column: Optional[str] = None
    label_column: Optional[str] = None
    class_names: list = field(default_factory=list)
    class_distribution: dict = field(default_factory=dict)
    missing_values: int = 0
    duplicate_rows: int = 0
    malformed_records: int = 0
    dataset_hash: Optional[str] = None
    error: Optional[str] = None

    @property
    def is_valid(self) -> bool:
        return (
            self.exists
            and self.error is None
            and self.text_column is not None
            and self.label_column is not None
            and self.total_records > 0
        )


@dataclass
class DatasetSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    text_column: str
    label_column: str
    random_seed: int


def _header_row_looks_real(df: pd.DataFrame) -> bool:
    """
    Decide whether the first row pandas consumed as a header actually
    looks like column names (short, identifier-like) rather than real
    data (a full sentence/headline). The classic all-data.csv ships
    with NO header row, so naively trusting `pd.read_csv`'s default
    header=True would silently swallow the first real record as a
    bogus header - this guards against that.
    """
    text_col, label_col = _detect_columns(df)
    if text_col is not None and label_col is not None:
        # Column names matched known text/label candidates by name -
        # that's strong evidence of a genuine header row.
        return True
    # Fall back to a length heuristic: real headers are short.
    return all(len(str(c)) <= 20 and " " not in str(c) for c in df.columns)


def _read_raw_csv(path: Path) -> pd.DataFrame:
    """
    The classic all-data.csv used for this kind of project ships with
    NO header row and two columns: label, text. But we must not assume
    that - we inspect both possibilities and pick whichever actually
    parses into a sane text/label shape, preferring a genuine header
    when one is detected and falling back to the headerless
    (label, text) layout otherwise.
    """
    last_error = None
    for encoding in _CANDIDATE_ENCODINGS:
        header_df = None
        try:
            candidate = pd.read_csv(path, encoding=encoding)
            if _looks_like_valid_frame(candidate) and _header_row_looks_real(candidate):
                header_df = candidate
        except Exception as exc:  # noqa: BLE001
            last_error = exc

        if header_df is not None:
            log.info("Loaded dataset with header, encoding=%s", encoding)
            return header_df

        # No genuine header detected - fall back to the common
        # headerless (label, text) layout.
        try:
            df = pd.read_csv(
                path, encoding=encoding, header=None,
                names=["label", "text"],
            )
            if _looks_like_valid_frame(df):
                log.info(
                    "Loaded dataset headerless (label,text), encoding=%s",
                    encoding,
                )
                return df
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    raise ValueError(f"Could not parse CSV with any known layout: {last_error}")


def _looks_like_valid_frame(df: pd.DataFrame) -> bool:
    return df.shape[1] >= 2 and df.shape[0] > 0


def _detect_columns(df: pd.DataFrame) -> tuple:
    cols_lower = {c.lower().strip(): c for c in df.columns}

    text_col = None
    for cand in _TEXT_COLUMN_CANDIDATES:
        if cand in cols_lower:
            text_col = cols_lower[cand]
            break

    label_col = None
    for cand in _LABEL_COLUMN_CANDIDATES:
        if cand in cols_lower:
            label_col = cols_lower[cand]
            break

    if text_col is None or label_col is None:
        # Heuristic fallback: the column with the longer average string
        # length is text; the column with few unique values is the label.
        str_cols = [c for c in df.columns if df[c].dtype == object]
        if len(str_cols) >= 2:
            avg_lens = {c: df[c].astype(str).str.len().mean() for c in str_cols}
            nunique = {c: df[c].nunique() for c in str_cols}
            if text_col is None:
                text_col = max(avg_lens, key=avg_lens.get)
            if label_col is None:
                candidates = [c for c in str_cols if c != text_col]
                if candidates:
                    label_col = min(candidates, key=lambda c: nunique[c])

    return text_col, label_col


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def inspect_dataset(path: Optional[Path] = None) -> DatasetReport:
    """
    Actually inspect the CSV on disk - never assume schema. This is
    meant to be called before any preprocessing/training pipeline runs,
    and its results are what the Dataset & Training tab displays.
    """
    path = Path(path) if path else config.DATASET_PATH

    if not path.exists():
        return DatasetReport(path=path, exists=False, error="File not found")

    try:
        df = _read_raw_csv(path)
    except Exception as exc:  # noqa: BLE001
        log.exception("Failed to read dataset at %s", path)
        return DatasetReport(path=path, exists=True, error=str(exc))

    text_col, label_col = _detect_columns(df)

    if text_col is None or label_col is None:
        return DatasetReport(
            path=path,
            exists=True,
            total_records=len(df),
            error=(
                "Could not confidently identify text/label columns. "
                f"Found columns: {list(df.columns)}"
            ),
        )

    working = df[[text_col, label_col]].copy()
    working.columns = ["__text__", "__label__"]

    malformed = working["__text__"].isna() | working["__label__"].isna()
    malformed_count = int(malformed.sum())

    working["__label__"] = normalize_labels(working["__label__"])
    duplicate_count = int(working.duplicated(subset=["__text__"]).sum())
    missing_count = int(working.isna().sum().sum())

    class_counts = working["__label__"].value_counts(dropna=True).to_dict()

    dataset_hash = _hash_file(path)

    unknown = [c for c in class_counts if c not in config.CLASS_LABELS and c != "nan"]
    if unknown:
        return DatasetReport(
            path=path, exists=True, total_records=len(df), text_column=text_col, label_column=label_col,
            class_names=sorted(class_counts.keys()), class_distribution=class_counts,
            dataset_hash=dataset_hash,
            error=(f"Unrecognised label values {unknown[:6]}. SentimentBench needs positive / neutral / "
                   "negative (bullish/bearish are mapped automatically). Numeric labels (0/1/2) differ per "
                   "dataset - convert them to words first."),
        )

    return DatasetReport(
        path=path,
        exists=True,
        total_records=len(df),
        text_column=text_col,
        label_column=label_col,
        class_names=sorted(class_counts.keys()),
        class_distribution=class_counts,
        missing_values=missing_count,
        duplicate_rows=duplicate_count,
        malformed_records=malformed_count,
        dataset_hash=dataset_hash,
    )


def load_clean_dataset(path: Optional[Path] = None) -> tuple:
    """
    Returns (cleaned_dataframe, report). Cleaning = drop missing text/label,
    drop exact duplicate texts, strip/lowercase labels, drop labels outside
    the observed class set edge cases (empty strings, 'nan').
    """
    report = inspect_dataset(path)
    if not report.is_valid:
        raise ValueError(f"Dataset invalid: {report.error}")

    df = _read_raw_csv(report.path)
    df = df[[report.text_column, report.label_column]].copy()
    df.columns = ["text", "label"]

    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = normalize_labels(df["label"])

    df = df[(df["text"] != "") & (df["label"] != "") & (df["label"] != "nan")]
    df = df.drop_duplicates(subset=["text"])
    df = df.dropna(subset=["text", "label"])
    df = df.reset_index(drop=True)

    log.info(
        "Cleaned dataset: %d records, classes=%s",
        len(df), sorted(df["label"].unique().tolist()),
    )
    return df, report


def make_splits(
    df: pd.DataFrame,
    random_seed: int = config.RANDOM_SEED,
    train_size: float = config.TRAIN_SPLIT,
    val_size: float = config.VAL_SPLIT,
    test_size: float = config.TEST_SPLIT,
) -> DatasetSplits:
    """
    Reproducible stratified split. Test set is only ever touched for
    final evaluation - callers must not use it to tune models.
    """
    assert abs((train_size + val_size + test_size) - 1.0) < 1e-6, (
        "Split proportions must sum to 1.0"
    )

    stratify_col = df["label"] if df["label"].nunique() > 1 else None

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_size + test_size),
        random_state=random_seed,
        stratify=stratify_col,
    )

    relative_test = test_size / (val_size + test_size)
    stratify_temp = temp_df["label"] if temp_df["label"].nunique() > 1 else None
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=random_seed,
        stratify=stratify_temp,
    )

    log.info(
        "Split dataset: train=%d val=%d test=%d (seed=%d)",
        len(train_df), len(val_df), len(test_df), random_seed,
    )

    return DatasetSplits(
        train=train_df.reset_index(drop=True),
        val=val_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
        text_column="text",
        label_column="label",
        random_seed=random_seed,
    )
