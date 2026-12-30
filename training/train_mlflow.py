
# =====================================================
# PROJET SMARTSHOP - SUIVI DES EXPERIENCES AVEC MLFLOW
# =====================================================

# 1. IMPORTATION DES BIBLIOTHEQUES
# -----------------------------------------------------

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# 2. CHARGEMENT DES DONNEES
# -----------------------------------------------------

# Charger les données brutes : le prétraitement est fait par le pipeline
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Séparer les variables explicatives et la variable cible Revenue
X_train = train.drop("Revenue", axis=1)
y_train = train["Revenue"]
X_test = test.drop("Revenue", axis=1)
y_test = test["Revenue"]

# Les autres colonnes sont numériques
colonnes_categorielles = ["Month", "VisitorType", "Weekend"]
colonnes_numeriques = list(X_train.columns.drop(colonnes_categorielles))


# Regrouper le prétraitement et le modèle dans un seul objet
# (mêmes étapes que dans le notebook 01)
def creer_pipeline(modele):
    encodage = ColumnTransformer([
        ("numeriques", "passthrough", colonnes_numeriques),
        ("categories", OneHotEncoder(drop="first", sparse_output=False), colonnes_categorielles)
    ])
    return Pipeline([
        ("encodage", encodage),
        ("standardisation", StandardScaler()),
        ("modele", modele)
    ])


# 3. CONFIGURATION DE MLFLOW
# -----------------------------------------------------

# Créer ou sélectionner l'expérience SmartShop
# Tous les essais seront regroupés dans cette expérience
mlflow.set_experiment("smartshop-purchase-prediction")


# 4. FONCTION POUR ENTRAINER ET SUIVRE UN MODELE
# -----------------------------------------------------

def suivre_modele(nom, modele, parametres):

    # Démarrer un nouveau run MLflow
    # Chaque run correspond à un essai d'entraînement
    with mlflow.start_run(run_name=nom):

        pipeline = creer_pipeline(modele)

        # Validation croisée (5 plis) sur les données d'entraînement
        # Ce score sert à choisir le champion, sans utiliser les données de test
        scores_cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1")

        # Entraîner le modèle avec toutes les données d'entraînement
        pipeline.fit(X_train, y_train)

        # Prédire la classe Revenue sur les données de test
        predictions = pipeline.predict(X_test)

        # Récupérer les probabilités de la classe acheteur (1)
        probabilites = pipeline.predict_proba(X_test)[:, 1]

        # Enregistrer les paramètres utilisés pour l'entraînement
        mlflow.log_params(parametres)

        # Calculer les métriques d'évaluation
        metriques = {
            "cv_f1": scores_cv.mean(),
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilites)
        }

        # Enregistrer les métriques dans MLflow
        mlflow.log_metrics(metriques)

        # Enregistrer le pipeline complet comme artefact MLflow
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            serialization_format="cloudpickle"
        )

        # Afficher les résultats de l'essai
        print(f"\nRun terminé : {nom}")
        for nom_metrique, valeur in metriques.items():
            print(f"{nom_metrique} : {valeur:.4f}")


# 5. PREMIER MODELE : LOGISTIC REGRESSION
# -----------------------------------------------------

# Initialiser Logistic Regression avec les mêmes paramètres
# que ceux utilisés dans notre notebook 02
modele_lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Lancer l'entraînement et enregistrer les résultats dans MLflow
suivre_modele(
    "Logistic Regression",
    modele_lr,
    {
        "model_type": "LogisticRegression",
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": 42
    }
)


# 6. DEUXIEME MODELE : RANDOM FOREST
# -----------------------------------------------------

# Initialiser Random Forest avec les paramètres
# utilisés dans notre notebook 02
modele_rf = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Lancer l'entraînement et enregistrer les résultats dans MLflow
suivre_modele(
    "Random Forest",
    modele_rf,
    {
        "model_type": "RandomForestClassifier",
        "n_estimators": 200,
        "class_weight": "balanced",
        "random_state": 42
    }
)


# 7. FIN DU SCRIPT
# -----------------------------------------------------

print("\nLes deux modèles ont été entraînés et suivis avec MLflow !")
