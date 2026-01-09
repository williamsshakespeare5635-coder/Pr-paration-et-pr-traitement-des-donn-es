import pandas as pd
import spacy

# Charger le dataset
CSV_PATH = "data/cnn_dailymail_sample.csv"
df = pd.read_csv(CSV_PATH)

# Charger spaCy
nlp = spacy.load("en_core_web_sm")

def advanced_clean(text):
    """
    Nettoyage avancé :
    - Retirer stopwords
    - Retirer chiffres et ponctuation
    - Lemmatization
    """
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

# Appliquer le nettoyage sur articles et résumés
df['article'] = df['article'].apply(advanced_clean)
df['resume'] = df['resume'].apply(advanced_clean)

# Sauvegarder le dataset nettoyé
df.to_csv("data/cnn_dailymail_cleaned.csv", index=False)
print("Prétraitement avancé terminé. Dataset sauvegardé dans cnn_dailymail_cleaned.csv")
