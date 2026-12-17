
# ==========================================
# CardioGlyc - Training et comparaison
# ==========================================

import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.inspection import permutation_importance


# ==========================================
# 1. Chargement des données
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

data = pd.read_csv(BASE_DIR / "diabetes.csv")

print("Dataset chargé avec succès !")
print("Nombre de lignes :", data.shape[0])
print("Nombre de colonnes :", data.shape[1])


# ==========================================
# 2. Préparation des données
# ==========================================

# Remplacer les valeurs 0 impossibles par NaN
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

data[zero_columns] = data[zero_columns].replace(0, np.nan)

# Séparation des variables explicatives et de la cible
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

features = X.columns.tolist()


# ==========================================
# 3. Séparation Train / Test
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDonnées séparées :")
print("Training :", X_train.shape[0])
print("Testing :", X_test.shape[0])


# ==========================================
# 4. Définition des modèles
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=15
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    )
}


# ==========================================
# 5. Création des pipelines
# ==========================================

def make_pipeline(classifier):

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", classifier)
    ])


# ==========================================
# 6. Validation croisée (5-Fold)
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "auc": "roc_auc"
}

results = []
trained_models = {}

print("\n========== COMPARAISON DES MODELES ==========\n")

for name, classifier in models.items():

    pipeline = make_pipeline(classifier)

    # Validation croisée sur les données d'entraînement
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    # Entraînement final sur les données d'entraînement
    pipeline.fit(X_train, y_train)

    # Prédictions sur les données de test
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Calcul des métriques
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba)

    # Stockage des résultats
    results.append({
        "Model": name,
        "CV Accuracy": cv_results["test_accuracy"].mean(),
        "CV Precision": cv_results["test_precision"].mean(),
        "CV Recall": cv_results["test_recall"].mean(),
        "CV F1": cv_results["test_f1"].mean(),
        "CV AUC": cv_results["test_auc"].mean(),
        "Test Accuracy": accuracy,
        "Test Precision": precision,
        "Test Recall": recall,
        "Test F1": f1,
        "Test AUC": auc
    })

    trained_models[name] = pipeline

    print(f"Modèle : {name}")
    print(f"Accuracy : {accuracy:.3f}")
    print(f"Precision : {precision:.3f}")
    print(f"Recall : {recall:.3f}")
    print(f"F1-score : {f1:.3f}")
    print(f"AUC : {auc:.3f}")
    print("-" * 40)


# ==========================================
# 7. Tableau comparatif
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV AUC",
    ascending=False
)

print("\n========== TABLEAU COMPARATIF ==========\n")
print(results_df.round(3).to_string(index=False))


# ==========================================
# 8. Sélection du meilleur modèle
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nMeilleur modèle :", best_model_name)


# ==========================================
# 9. Évaluation finale du meilleur modèle
# ==========================================

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

final_metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1": f1_score(y_test, y_pred, zero_division=0),
    "auc": roc_auc_score(y_test, y_proba)
}

print("\n========== MEILLEUR MODELE ==========")
print("Modèle :", best_model_name)

for metric, value in final_metrics.items():
    print(f"{metric.upper()} : {value:.3f}")

print("\nMatrice de confusion :")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nRapport de classification :")
print(classification_report(y_test, y_pred, zero_division=0))


# ==========================================
# 10. Importance des variables
# ==========================================

importance_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="roc_auc"
)

importances = importance_result.importances_mean

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(
    by="Importance",
    ascending=False
)

print("\n========== IMPORTANCE DES VARIABLES ==========")
print(feature_importance.to_string(index=False))


# ==========================================
# 11. Sauvegarde du modèle
# ==========================================

model_data = {
    "model": best_model,
    "model_name": best_model_name,
    "metrics": final_metrics,
    "results": results_df.to_dict(orient="records"),
    "features": features,
    "importances": importances.tolist(),
    "feature_importance": feature_importance.to_dict(orient="records"),
    "confusion_matrix": cm.tolist(),
    "n_train": len(X_train),
    "n_test": len(X_test)
}

joblib.dump(
    model_data,
    BASE_DIR / "model_new.pkl"
)

print("\n====================================")
print("Modèle sauvegardé avec succès !")
print("Fichier : model_new.pkl")
print("====================================")
