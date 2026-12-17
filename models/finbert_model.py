"""
models/finbert_model.py

Financial-domain transformer: ProsusAI/finbert, fine-tuned (where
feasible) on the labelled dataset. If fine-tuning cannot be completed
on the user's hardware, the application must fall back to the
pretrained checkpoint and clearly label it as NOT fine-tuned - see
TransformerSentimentModel.metadata["fine_tuned"], which the GUI reads
directly rather than assuming success.
"""

import config
from models._transformer_base import TransformerSentimentModel


class FinBertModel(TransformerSentimentModel):
    display_name = "FinBERT"
    hf_model_id = config.FINBERT_MODEL_ID
    save_dir = config.FINBERT_MODEL_DIR
