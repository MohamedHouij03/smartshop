
# =====================================================
# PROJET SMARTSHOP - LECTURE ET COMPARAISON DES RUNS
# =====================================================

# 1. IMPORTATION DE MLFLOW ET PANDAS
import mlflow
import pandas as pd


# 2. RECUPERATION DES RUNS DE L'EXPERIENCE
# -----------------------------------------------------

# Rechercher tous les runs de notre expérience
# et les classer par F1-score de validation croisée décroissant
runs = mlflow.search_runs(
    experiment_names=["smartshop-purchase-prediction"],
    order_by=["metrics.cv_f1 DESC"]
)


# 3. VERIFICATION DES RESULTATS
# -----------------------------------------------------

# Vérifier si des runs existent
if runs.empty:
    print("Aucun run trouvé dans MLflow.")

else:

    # 4. AFFICHAGE DES METRIQUES
    # -------------------------------------------------

    # Sélectionner les colonnes importantes
    resultats = runs[
        [
            "tags.mlflow.runName",
            "metrics.cv_f1",
            "metrics.accuracy",
            "metrics.precision",
            "metrics.recall",
            "metrics.f1",
            "metrics.roc_auc"
        ]
    ]

    # Renommer les colonnes pour faciliter la lecture
    resultats.columns = [
        "Modele",
        "CV F1-score",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC"
    ]

    print("\nCOMPARAISON DES MODELES :")
    print(resultats.to_string(index=False))


    # 5. IDENTIFICATION DU MEILLEUR MODELE
    # -------------------------------------------------

    # Récupérer le run ayant le meilleur F1-score de validation croisée
    meilleur_run = runs.iloc[0]

    print("\nMEILLEUR MODELE :")
    print("Nom :", meilleur_run["tags.mlflow.runName"])
    print("Run ID :", meilleur_run["run_id"])
    print("CV F1-score :", round(meilleur_run["metrics.cv_f1"], 4))
    print("F1-score :", round(meilleur_run["metrics.f1"], 4))
    print("ROC-AUC :", round(meilleur_run["metrics.roc_auc"], 4))
