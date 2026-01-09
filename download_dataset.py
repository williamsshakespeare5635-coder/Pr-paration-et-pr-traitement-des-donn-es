from datasets import load_dataset
import pandas as pd

# Charger le dataset CNN/DailyMail
dataset = load_dataset("cnn_dailymail", "3.0.0")

# Exemple : récupérer les 10 premiers articles pour tester
train_data = dataset['train'][:10]

# Convertir en DataFrame
df = pd.DataFrame(train_data)

# On garde uniquement 'article' et 'highlights' (résumé)
df = df[['article', 'highlights']]
df.rename(columns={'highlights': 'resume'}, inplace=True)

# Sauvegarder dans /data
df.to_csv("data/cnn_dailymail_sample.csv", index=False)

print("Dataset téléchargé et sauvegardé dans data/cnn_dailymail_sample.csv")
