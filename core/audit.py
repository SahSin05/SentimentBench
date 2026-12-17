"""core/audit.py - train/test leakage audit.

A test sentence that is (nearly) identical to a training sentence is
easier than a genuinely unseen one and inflates every model's score. We
flag test rows whose TF-IDF cosine similarity to ANY training row is at
least `threshold`, so the evaluator can also report metrics on the
"clean" remainder.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from core.preprocessing import clean_for_classical_model


def near_duplicate_mask(train_texts, test_texts,
                        threshold: float = config.LEAKAGE_COSINE_THRESHOLD) -> np.ndarray:
    tr = [clean_for_classical_model(t) for t in train_texts]
    te = [clean_for_classical_model(t) for t in test_texts]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(tr)
    xtr, xte = vec.transform(tr).T.tocsr(), vec.transform(te)
    best = np.zeros(xte.shape[0])
    for i in range(0, xte.shape[0], 500):
        best[i:i + 500] = (xte[i:i + 500] @ xtr).toarray().max(axis=1)
    return best >= threshold
