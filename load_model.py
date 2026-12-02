import joblib

# Charger le modèle sauvegardé
model = joblib.load("classifier.joblib")

print("Modèle chargé avec succès !")
print(model)
