import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    recall_score,
    precision_score,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
)

# Configuration MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Diabetes-Readmission-Prediction")

RANDOM_STATE = 42
def prepare_data(file_path="diabetic_data_prepared.csv"):
    """
    Charge les données préparées et crée les jeux d'apprentissage et de test.
    """
    data = pd.read_csv(file_path)

    if "readmit_30" not in data.columns:
        raise ValueError("La colonne readmit_30 est absente du fichier.")

    if "segment" not in data.columns:
        raise ValueError("La colonne segment est absente du fichier.")

    X = data.drop(columns=["readmit_30", "segment"])
    y = data["readmit_30"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    print("Données chargées :", data.shape)
    print("Entraînement :", X_train.shape)
    print("Test :", X_test.shape)

    return X_train, X_test, y_train, y_test



def train_model(X_train, y_train):
    """
    Entraîne les modèles et enregistre les expériences dans MLflow.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    searches = {
        "Régression logistique": GridSearchCV(
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    solver="lbfgs"
                )),
            ]),
            {"clf__C": [0.001, 0.01, 0.1, 1]},
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
        ),
        "Arbre de décision": GridSearchCV(
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),
            {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [50, 200]},
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
        ),
        "Forêt aléatoire": GridSearchCV(
            RandomForestClassifier(
                n_estimators=250,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            {"max_depth": [10, 16], "min_samples_leaf": [10, 40]},
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
        ),
        "Gradient Boosting": GridSearchCV(
            HistGradientBoostingClassifier(
                class_weight="balanced",
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=RANDOM_STATE,
            ),
            {"learning_rate": [0.03, 0.1], "max_depth": [3, 6]},
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
        ),
    }

    models = {}

    # Entraînement de la baseline
    with mlflow.start_run(run_name="Baseline majoritaire"):
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(X_train, y_train)

        mlflow.log_param("strategy", "most_frequent")
        mlflow.sklearn.log_model(baseline, name="model")

        models["Baseline (majoritaire)"] = baseline

    # Entraînement des modèles avec GridSearchCV
    for name, search in searches.items():
        print(f"\nEntraînement : {name}")

        with mlflow.start_run(run_name=name):
            search.fit(X_train, y_train)

            model = search.best_estimator_
            models[name] = model

            mlflow.log_params({
                key: str(value)
                for key, value in search.best_params_.items()
            })

            mlflow.log_metric(
                "cv_roc_auc",
                float(search.best_score_)
            )

            if name == "Forêt aléatoire":
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    registered_model_name="Diabetes-Readmission-RandomForest",
                    skops_trusted_types=[
                        "sklearn.tree._tree.Tree",
                        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
                    ]
                )
            else:
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    skops_trusted_types=[
                        "sklearn.tree._tree.Tree",
                        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
                    ]
                )

            print("Meilleurs paramètres :", search.best_params_)
            print("ROC-AUC CV :", round(search.best_score_, 4))

    return models



def evaluate_model(models, X_test, y_test):
    """
    Évalue les modèles et enregistre les métriques dans MLflow.
    """
    rows = []

    for name, model in models.items():
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "ROC-AUC": roc_auc_score(y_test, probabilities),
            "PR-AUC": average_precision_score(y_test, probabilities),
            "Rappel": recall_score(y_test, predictions),
            "Précision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "F1": f1_score(y_test, predictions),
            "Balanced accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "Accuracy": accuracy_score(y_test, predictions),
        }

        rows.append({"Modèle": name, **metrics})

        # Enregistrer les métriques dans un Run MLflow
        with mlflow.start_run(run_name=f"Evaluation - {name}"):
            mlflow.log_metrics({
                key.lower().replace(" ", "_").replace("-", "_"): float(value)
                for key, value in metrics.items()
            })

    results = pd.DataFrame(rows).set_index("Modèle")

    print("\nRésultats de l'évaluation :")
    print(results.round(3))

    return results


def save_model(model, file_path="best_model.joblib"):
    """
    Sauvegarde un modèle avec joblib.
    """
    joblib.dump(model, file_path)
    print("Modèle sauvegardé dans :", file_path)


def load_model(file_path="mlflow_model"):
    """
    Charge le modèle enregistré avec MLflow.
    """
    model = mlflow.sklearn.load_model(file_path)
    print("Modèle MLflow chargé depuis :", file_path)
    return model

def predict(model, features):
    """
    Prédit la réadmission à 30 jours pour un patient.

    Args:
        model: modèle entraîné (doit connaître feature_names_in_).
        features (dict): variables du patient. Les variables absentes valent 0.

    Returns:
        dict: classe prédite et probabilité de réadmission.

    Raises:
        ValueError: si une variable n'existe pas dans le modèle.
    """
    columns = list(model.feature_names_in_)
    unknown = sorted(set(features) - set(columns))

    if unknown:
        raise ValueError(f"Variables inconnues : {unknown}")

    row = pd.DataFrame([features]).reindex(columns=columns, fill_value=0)

    return {
        "prediction": int(model.predict(row)[0]),
        "probability": round(float(model.predict_proba(row)[0][1]), 4),
    }
