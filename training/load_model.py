
# =====================================================
# PROJET SMARTSHOP - CHARGEMENT DU MODELE DEPUIS MLFLOW
# =====================================================

import mlflow
import mlflow.sklearn

# 1. URI du modele dans le Model Registry
model_uri = "models:/smartshop-purchase-prediction@champion"

# 2. Chargement du modele
modele = mlflow.sklearn.load_model(model_uri)

print("Modele charge avec succes !")
print("Type du modele :", type(modele))
print("Nombre d'arbres :", modele.n_estimators)
