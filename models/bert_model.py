"""
models/bert_model.py

General-domain BERT: textattack/bert-base-uncased-SST-2, fine-tuned (where
feasible) on the labelled financial dataset so its predictions are
comparable to Naive Bayes and FinBERT on the same task/classes.
"""

import config
from models._transformer_base import TransformerSentimentModel


class BertModel(TransformerSentimentModel):
    display_name = "BERT"
    hf_model_id = config.BERT_MODEL_ID
    save_dir = config.BERT_MODEL_DIR
