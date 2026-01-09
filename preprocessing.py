
# preprocessing.py

import pandas as pd
from transformers import BartTokenizer
import torch
from torch.utils.data import Dataset

# ------------------ CONFIG ------------------
CSV_PATH = "data/cnn_dailymail_cleaned.csv"  # Utiliser le dataset nettoyé
MODEL_NAME = "facebook/bart-large-cnn"       # Tokenizer BART
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128

# ------------------ CHARGEMENT DATA ------------------
df = pd.read_csv(CSV_PATH)

print("Exemple de dataset chargé :\n")
print(df.head())

# ------------------ TOKENIZATION ------------------
tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)

class SummarizationDataset(Dataset):
    def __init__(self, articles, summaries, tokenizer, max_input_len, max_target_len):
        self.articles = articles
        self.summaries = summaries
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.articles)

    def __getitem__(self, idx):
        article = str(self.articles[idx])
        summary = str(self.summaries[idx])

        # Tokenisation de l'article (input)
        inputs = self.tokenizer(
            article,
            max_length=self.max_input_len,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )

        # Tokenisation du résumé (target)
        targets = self.tokenizer(
            summary,
            max_length=self.max_target_len,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )

        return {
            'input_ids': inputs['input_ids'].squeeze(),       # Converti en vecteur PyTorch
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': targets['input_ids'].squeeze()
        }

# ------------------ CRÉATION DU DATASET ------------------
dataset = SummarizationDataset(
    df['article'].tolist(),
    df['resume'].tolist(),
    tokenizer,
    MAX_INPUT_LENGTH,
    MAX_TARGET_LENGTH
)

print(f"\nDataset prêt pour l'entraînement. Nombre d'exemples : {len(dataset)}")
