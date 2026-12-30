
# =====================================================
# PROJET SMARTSHOP - CHARGEMENT DU MEILLEUR MODELE
# =====================================================

# 1. IMPORTATION DES BIBLIOTHEQUES
import mlflow
import mlflow.sklearn


# 2. RECHERCHER LE MEILLEUR RUN
# -----------------------------------------------------

# Récupérer les runs classés par F1-score de validation croisée décroissant
runs = mlflow.search_runs(
    experiment_names=["smartshop-purchase-prediction"],
    order_by=["metrics.cv_f1 DESC"]
)

# Vérifier que des runs existent
if runs.empty:
    raise ValueError("Aucun modèle trouvé dans MLflow.")

# Récupérer le meilleur run
meilleur_run = runs.iloc[0]

# Extraire son identifiant
run_id = meilleur_run["run_id"]


# 3. CHARGER LE MODELE ENREGISTRE
# -----------------------------------------------------

# Construire le chemin du modèle dans MLflow
model_uri = f"runs:/{run_id}/model"

# Charger le modèle sans refaire l'entraînement
modele = mlflow.sklearn.load_model(model_uri)


# 4. AFFICHER LES INFORMATIONS
# -----------------------------------------------------

print("Meilleur modèle chargé avec succès !")
print("Nom :", meilleur_run["tags.mlflow.runName"])
print("Run ID :", run_id)
print("CV F1-score :", round(meilleur_run["metrics.cv_f1"], 4))
print("F1-score :", round(meilleur_run["metrics.f1"], 4))
print("ROC-AUC :", round(meilleur_run["metrics.roc_auc"], 4))

print("\nType du modèle :", type(modele).__name__)
