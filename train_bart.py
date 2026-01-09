# train_bart.py

import torch
from torch.utils.data import DataLoader
from transformers import BartForConditionalGeneration, get_scheduler
from torch.optim import AdamW

from preprocessing import dataset
from tqdm import tqdm

# ------------------ CONFIG ------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 2            # Ajuste selon ta RAM/GPU
NUM_EPOCHS = 3            # Nombre d'époques pour l'entraînement
LEARNING_RATE = 3e-5
MODEL_NAME = "facebook/bart-large-cnn"
MAX_GRAD_NORM = 1.0       # Pour gradient clipping

# ------------------ DATA LOADER ------------------
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ------------------ CHARGEMENT DU MODELE ------------------
model = BartForConditionalGeneration.from_pretrained(MODEL_NAME)
model.to(DEVICE)

# ------------------ OPTIMISEUR ------------------
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

# Scheduler pour le learning rate (optionnel)
num_training_steps = NUM_EPOCHS * len(dataloader)
scheduler = get_scheduler(
    "linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
)

# ------------------ BOUCLE D'ENTRAÎNEMENT ------------------
progress_bar = tqdm(range(num_training_steps))
model.train()

for epoch in range(NUM_EPOCHS):
    print(f"\n--- Époque {epoch+1}/{NUM_EPOCHS} ---")
    for batch in dataloader:
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        labels = batch['labels'].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)

    print(f"Perte moyenne à l'époque {epoch+1}: {loss.item():.4f}")

# ------------------ SAUVEGARDE DU MODELE ------------------
model.save_pretrained("bart_finetuned")
print("\n✅ Modèle BART entraîné et sauvegardé dans 'bart_finetuned'")
