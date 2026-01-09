import pandas as pd

# Charger le CSV
df = pd.read_csv("data/cnn_dailymail_sample.csv")

# Afficher les 5 premiers articles
print(df.head())

# Afficher des infos sur le dataset
print("\nNombre d'articles :", len(df))
print("Colonnes :", df.columns)
