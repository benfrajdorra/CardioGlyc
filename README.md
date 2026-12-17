# CardioGlyc : prédiction du risque de diabète

Projet de Machine Learning (classification binaire) sur le dataset Pima Indians Diabetes.
Cinq modèles (Régression logistique, KNN, SVM, Random Forest, Gradient Boosting) sont comparés
par validation croisée à 5 folds ; le meilleur AUC moyen est retenu (régression logistique).
L'interface est développée avec Streamlit et inclut une explication individuelle SHAP.

## Lancer le projet

```bash
pip install -r requirements.txt
python train_new.py        # entraîne les modèles et génère model_new.pkl
streamlit run app_new.py
```

## Contenu

- `app_new.py` : application Streamlit (prédiction, SHAP, analyse ML)
- `train_new.py` : entraînement, comparaison et sauvegarde du modèle
- `model_new.pkl` : modèle entraîné
- `diabetes.csv` : jeu de données

Projet éducatif : cet outil ne remplace pas un avis médical.
