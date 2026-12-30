
# =====================================================
# PROJET SMARTSHOP - CHARGEMENT DU MODELE DEPUIS MLFLOW
# =====================================================

import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

# 1. URI du modele dans le Model Registry
model_uri = "models:/smartshop-purchase-prediction@champion"

# 2. Chargement du modele
modele = mlflow.sklearn.load_model(model_uri)

print("Modele charge avec succes !")
print("Type du modele :", type(modele).__name__)

# 3. Affichage du classifieur (fonctionne avec tous les types de modeles)
# Dans un Pipeline, le classifieur est la derniere etape
classifieur = modele[-1] if isinstance(modele, Pipeline) else modele
print("Classifieur :", type(classifieur).__name__)
print("Parametres :", classifieur.get_params())
