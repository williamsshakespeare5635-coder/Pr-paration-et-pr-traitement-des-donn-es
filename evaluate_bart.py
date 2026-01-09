# evaluate_bart.py

import torch
from transformers import BartForConditionalGeneration, BartTokenizer, GenerationConfig
import evaluate

from preprocessing import dataset, tokenizer, MAX_INPUT_LENGTH, MAX_TARGET_LENGTH

# ------------------ CONFIG ------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "bart_finetuned"  # chemin vers ton modèle fine-tuné
BATCH_SIZE = 2

# ------------------ CHARGEMENT DU MODELE ------------------
model = BartForConditionalGeneration.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

# ------------------ METRIC ROUGE ------------------
rouge = evaluate.load("rouge")

# ------------------ EVALUATION ------------------
all_preds = []
all_labels = []

for i in range(0, len(dataset), BATCH_SIZE):
    # On récupère un batch du dataset tokenisé
    batch = [dataset[j] for j in range(i, min(i+BATCH_SIZE, len(dataset)))]

    input_ids = torch.stack([x['input_ids'] for x in batch]).to(DEVICE)
    attention_mask = torch.stack([x['attention_mask'] for x in batch]).to(DEVICE)
    labels = [tokenizer.decode(x['labels'], skip_special_tokens=True) for x in batch]

    # ------------------ GÉNÉRATION DES RÉSUMÉS ------------------
    gen_config = GenerationConfig(
        max_length=MAX_TARGET_LENGTH,
        num_beams=4,
        early_stopping=True,
        length_penalty=1.0,
        decoder_start_token_id=tokenizer.bos_token_id  # important pour BART
    )

    with torch.no_grad():
        summaries = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_config
        )

    preds = [tokenizer.decode(x, skip_special_tokens=True) for x in summaries]

    all_preds.extend(preds)
    all_labels.extend(labels)

# ------------------ CALCUL DES SCORES ------------------
results = rouge.compute(predictions=all_preds, references=all_labels)
print("\n=== Résultats ROUGE ===")
for key, value in results.items():
    # value est déjà un float, pas un objet
    print(f"{key}: {value:.4f}")
