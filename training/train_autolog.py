

# 1. IMPORTATION DES BIBLIOTHEQUES
# -----------------------------------------------------

# Configuration du moteur graphique
# Evite les conflits avec Tkinter sous Windows
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import mlflow
import mlflow.sklearn


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)



# 2. CHARGEMENT DES DONNEES PRETRAITEES
# -----------------------------------------------------

# Charger les variables explicatives d'entrainement et de test
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

# Charger la variable cible Revenue
# squeeze() transforme le DataFrame en Series
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print("Donnees chargees avec succes !")
print("Dimensions X_train :", X_train.shape)
print("Dimensions X_test :", X_test.shape)


# 3. CONFIGURATION DE MLFLOW
# -----------------------------------------------------

# Creer ou selectionner l'experience SmartShop
# Les nouveaux runs seront ajoutes a cette experience
mlflow.set_experiment("smartshop-purchase-prediction")

# Activer le suivi automatique des modeles Scikit-Learn
# MLflow enregistrera automatiquement les parametres,
# les metriques disponibles pendant fit() et le modele
mlflow.sklearn.autolog()

print("\nMLflow Autolog active !")


# 4. FONCTION POUR ENTRAINER ET EVALUER UN MODELE
# -----------------------------------------------------

def entrainer_modele(nom, modele):

    # Demarrer un nouveau run MLflow
    # Chaque run correspond a un essai d'entrainement
    with mlflow.start_run(run_name=nom):

        # Entrainement du modele
        # Autolog enregistre automatiquement les informations
        # relatives a cet entrainement
        modele.fit(X_train, y_train)

        # Predire les classes sur les donnees de test
        predictions = modele.predict(X_test)

        # Recuperer les probabilites de la classe acheteur (1)
        probabilites = modele.predict_proba(X_test)[:, 1]

        # Calculer les metriques sur les donnees de test
        metriques = {
            "test_accuracy": accuracy_score(y_test, predictions),

            "test_precision": precision_score(
                y_test, predictions, zero_division=0
            ),

            "test_recall": recall_score(
                y_test, predictions, zero_division=0
            ),

            "test_f1": f1_score(
                y_test, predictions, zero_division=0
            ),

            "test_roc_auc": roc_auc_score(
                y_test, probabilites
            )
        }

        # Enregistrer les metriques de test dans MLflow
        # Ces metriques sont calculees manuellement apres predict()
        mlflow.log_metrics(metriques)

        # Afficher les resultats de l'entrainement
        print(f"\nRun termine : {nom}")

        for nom_metrique, valeur in metriques.items():
            print(f"{nom_metrique} : {valeur:.4f}")


# 5. PREMIER MODELE : LOGISTIC REGRESSION
# -----------------------------------------------------

# Initialiser Logistic Regression avec les memes parametres
# que ceux utilises dans notre projet
modele_lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Lancer l'entrainement et le suivi automatique
entrainer_modele(
    "Logistic Regression Autolog",
    modele_lr
)


# 6. DEUXIEME MODELE : RANDOM FOREST
# -----------------------------------------------------

# Initialiser Random Forest avec les memes parametres
# que ceux utilises dans notre projet
modele_rf = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Lancer l'entrainement et le suivi automatique
entrainer_modele(
    "Random Forest Autolog",
    modele_rf
)


# 7. FIN DU SCRIPT
# -----------------------------------------------------

print("\nLes deux modeles ont ete suivis automatiquement avec MLflow !")
